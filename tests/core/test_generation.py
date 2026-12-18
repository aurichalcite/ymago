"""
Tests for ymago core generation orchestration.

This module tests the process_generation_job function and the complete
workflow from job input to result output with mocked dependencies,
including cloud storage and webhook notifications.
"""

import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from ymago.core.generation import (
    GenerationError,
    StorageError,
    _create_temp_file,
    _generate_filename,
    process_generation_job,
)
from ymago.models import GenerationJob


class TestGenerateFilename:
    """Test the _generate_filename function."""

    def test_generate_filename_with_custom_filename(self, sample_generation_job):
        """Test filename generation with custom filename."""
        job = sample_generation_job
        job.output_filename = "custom_name"

        filename = _generate_filename(job)

        assert filename == "custom_name.png"

    def test_generate_filename_from_prompt(self):
        """Test filename generation from prompt."""
        job = GenerationJob(
            prompt="A beautiful sunset over mountains",
            output_filename=None,
        )

        filename = _generate_filename(job)

        # Should be sanitized prompt + UUID (note: first letter is capitalized)
        assert filename.startswith("A_beautiful_sunset_over_mountains_")
        assert filename.endswith(".png")
        assert len(filename.split("_")[-1].replace(".png", "")) == 8  # UUID length

    def test_generate_filename_sanitizes_special_characters(self):
        """Test filename generation sanitizes special characters."""
        job = GenerationJob(
            prompt='Test/with\\special:characters*and?quotes"',
            output_filename=None,
        )

        filename = _generate_filename(job)

        # Should not contain special characters
        assert "/" not in filename
        assert "\\" not in filename
        assert ":" not in filename
        assert "*" not in filename
        assert "?" not in filename
        assert '"' not in filename

    def test_generate_filename_truncates_long_prompts(self):
        """Test filename generation truncates very long prompts."""
        long_prompt = "word " * 100  # Very long prompt
        job = GenerationJob(prompt=long_prompt, output_filename=None)

        filename = _generate_filename(job)

        # Should be truncated to reasonable length
        assert len(filename) < 100
        assert filename.endswith(".png")


class TestCreateTempFile:
    """Test the _create_temp_file function."""

    @pytest.mark.asyncio
    async def test_create_temp_file_success(self, sample_image_bytes):
        """Test successful temporary file creation."""
        with (
            patch("ymago.core.generation.tempfile.mkstemp") as mock_mkstemp,
            patch("ymago.core.generation.aiofiles.open", create=True) as mock_open,
            patch("os.close") as mock_close,
        ):
            # Mock tempfile creation
            mock_fd = 123
            mock_path = "/tmp/temp_image_abc123"
            mock_mkstemp.return_value = (mock_fd, mock_path)

            # Mock file writing
            mock_file = AsyncMock()
            mock_open.return_value.__aenter__.return_value = mock_file

            result = await _create_temp_file(sample_image_bytes)

            assert result == Path(mock_path)
            mock_mkstemp.assert_called_once_with(suffix=".png", prefix="ymago_")
            mock_close.assert_called_once_with(mock_fd)
            mock_file.write.assert_called_once_with(sample_image_bytes)

    @pytest.mark.asyncio
    async def test_create_temp_file_write_error(self, sample_image_bytes):
        """Test temporary file creation handles write errors."""
        with (
            patch("ymago.core.generation.tempfile.mkstemp") as mock_mkstemp,
            patch("ymago.core.generation.aiofiles.open", create=True) as mock_open,
            patch("os.close") as mock_close,
        ):
            mock_fd = 123
            mock_path = "/tmp/temp_image_abc123"
            mock_mkstemp.return_value = (mock_fd, mock_path)

            # Mock file write error
            mock_file = AsyncMock()
            mock_file.write.side_effect = OSError("Disk full")
            mock_open.return_value.__aenter__.return_value = mock_file

            with pytest.raises(
                GenerationError, match="Failed to create temporary file"
            ):
                await _create_temp_file(sample_image_bytes)

            # File descriptor should still be closed
            mock_close.assert_called_once_with(mock_fd)


class TestProcessGenerationJob:
    """Test the process_generation_job function."""

    @pytest.mark.asyncio
    async def test_process_generation_job_success(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test successful generation job processing."""
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
            patch("ymago.core.generation.LocalStorageUploader") as mock_uploader_class,
            patch("ymago.core.generation.aiofiles.os.remove") as mock_remove,
            patch("ymago.core.generation.aiofiles.os.path.exists") as mock_exists,
        ):
            # Mock API call
            mock_generate.return_value = sample_image_bytes

            # Mock temp file creation
            temp_path = Path("/tmp/temp_image_123.png")
            mock_create_temp.return_value = temp_path

            # Mock storage uploader
            mock_uploader = AsyncMock()
            final_path = "/output/test_image.png"
            mock_uploader.upload.return_value = final_path
            mock_uploader_class.return_value = mock_uploader

            # Mock file size and existence
            mock_exists.return_value = True

            # Record start time for timing validation
            start_time = time.time()

            result = await process_generation_job(sample_generation_job, sample_config)

            end_time = time.time()

            # Verify result structure
            assert result.local_path == Path(final_path)
            assert result.job == sample_generation_job
            assert result.file_size_bytes == len(sample_image_bytes)
            assert result.generation_time_seconds is not None
            assert 0 <= result.generation_time_seconds <= (end_time - start_time)

            # Verify metadata
            assert result.metadata["api_model"] == sample_generation_job.image_model
            assert result.metadata["prompt_length"] == len(sample_generation_job.prompt)
            assert result.metadata["media_size_bytes"] == len(sample_image_bytes)
            assert "final_filename" in result.metadata
            assert result.metadata["storage_backend"] == "local"
            assert "generation_timestamp" in result.metadata

            # Verify API call
            mock_generate.assert_called_once_with(
                prompt=sample_generation_job.prompt,
                api_key=sample_config.auth.google_api_key,
                model=sample_generation_job.image_model,
                seed=sample_generation_job.seed,
                quality=sample_generation_job.quality,
                aspect_ratio=sample_generation_job.aspect_ratio,
                negative_prompt=sample_generation_job.negative_prompt,
                source_image=None,  # No source image in this test
            )

            # Verify storage operations
            mock_uploader_class.assert_called_once_with(
                base_directory=sample_config.defaults.output_path, create_dirs=True
            )
            mock_uploader.upload.assert_called_once()

            # Verify cleanup
            mock_remove.assert_called_once_with(temp_path)

    @pytest.mark.asyncio
    async def test_process_generation_job_api_error(
        self, sample_generation_job, sample_config
    ):
        """Test generation job processing with API error."""
        with patch(
            "ymago.core.generation.generate_image", new_callable=AsyncMock
        ) as mock_generate:
            # Mock API error
            from ymago.api import APIError

            mock_generate.side_effect = APIError("API quota exceeded")

            with pytest.raises(GenerationError, match="Generation job failed"):
                await process_generation_job(sample_generation_job, sample_config)

    @pytest.mark.asyncio
    async def test_process_generation_job_storage_error(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test generation job processing with storage error."""
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
            patch("ymago.core.generation.LocalStorageUploader") as mock_uploader_class,
            patch("ymago.core.generation.aiofiles.os.remove") as mock_remove,
            patch("ymago.core.generation.aiofiles.os.path.exists") as mock_exists,
        ):
            # Mock successful API call
            mock_generate.return_value = sample_image_bytes

            # Mock temp file creation
            temp_path = Path("/tmp/temp_image_123.png")
            mock_create_temp.return_value = temp_path

            # Mock storage error
            mock_uploader = AsyncMock()
            mock_uploader.upload.side_effect = OSError("Permission denied")
            mock_uploader_class.return_value = mock_uploader

            # Mock file size and existence (won't be reached due to error)
            mock_exists.return_value = True

            with pytest.raises(StorageError, match="Failed to save image to storage"):
                await process_generation_job(sample_generation_job, sample_config)

            # Verify cleanup still happens
            mock_remove.assert_called_once_with(temp_path)

    @pytest.mark.asyncio
    async def test_process_generation_job_temp_file_error(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test generation job processing with temp file creation error."""
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
        ):
            # Mock successful API call
            mock_generate.return_value = sample_image_bytes

            # Mock temp file creation error
            mock_create_temp.side_effect = OSError("No space left on device")

            with pytest.raises(GenerationError, match="Generation job failed"):
                await process_generation_job(sample_generation_job, sample_config)

    @pytest.mark.asyncio
    async def test_process_generation_job_cleanup_on_error(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test cleanup occurs even when storage fails."""
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
            patch("ymago.core.generation.LocalStorageUploader") as mock_uploader_class,
            patch("ymago.core.generation.aiofiles.os.remove") as mock_remove,
            patch("ymago.core.generation.aiofiles.os.path.exists") as mock_exists,
        ):
            # Mock successful API call and temp file creation
            mock_generate.return_value = sample_image_bytes
            temp_path = Path("/tmp/temp_image_123.png")
            mock_create_temp.return_value = temp_path

            # Mock storage failure
            mock_uploader = AsyncMock()
            mock_uploader.upload.side_effect = Exception("Storage failed")
            mock_uploader_class.return_value = mock_uploader

            # Mock file size and existence
            mock_exists.return_value = True

            with pytest.raises(StorageError):
                await process_generation_job(sample_generation_job, sample_config)

            # Verify cleanup was attempted
            mock_remove.assert_called_once_with(temp_path)

    @pytest.mark.asyncio
    async def test_process_generation_job_from_local_file(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test generation job processing with a local file as source image."""
        local_image_path = "/path/to/local/image.png"
        sample_generation_job.from_image = local_image_path

        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch(
                "ymago.core.generation.read_image_from_path", new_callable=AsyncMock
            ) as mock_read_image,
            patch(
                "ymago.core.generation.download_image", new_callable=AsyncMock
            ) as mock_download_image,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
            patch("ymago.core.generation.LocalStorageUploader") as mock_uploader_class,
            patch("ymago.core.generation.aiofiles.os.remove"),
            patch("ymago.core.generation.aiofiles.os.path.exists"),
        ):
            mock_generate.return_value = sample_image_bytes
            mock_read_image.return_value = b"local_image_bytes"
            mock_create_temp.return_value = Path("/tmp/temp.png")
            mock_uploader = AsyncMock()
            mock_uploader.upload.return_value = "/output/test.png"
            mock_uploader_class.return_value = mock_uploader

            await process_generation_job(sample_generation_job, sample_config)

            mock_read_image.assert_called_once()
            # Get the path argument from the call
            call_path = mock_read_image.call_args[0][0]
            assert str(call_path) == local_image_path

            mock_download_image.assert_not_called()
            mock_generate.assert_called_once()
            # Check that the local image bytes were passed to the generator
            assert mock_generate.call_args[1]["source_image"] == b"local_image_bytes"

    @pytest.mark.asyncio
    async def test_process_generation_job_file_size_calculation(
        self, sample_generation_job, sample_config
    ):
        """Test file size calculation in generation result."""
        large_image_data = b"x" * 5000000  # 5MB of data

        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
            patch("ymago.core.generation.LocalStorageUploader") as mock_uploader_class,
            patch("ymago.core.generation.aiofiles.os.remove"),
            patch("ymago.core.generation.aiofiles.os.path.exists") as mock_exists,
        ):
            # Mock API call with large data
            mock_generate.return_value = large_image_data

            # Mock temp file creation
            temp_path = Path("/tmp/temp_image_123.png")
            mock_create_temp.return_value = temp_path

            # Mock storage uploader
            mock_uploader = AsyncMock()
            mock_uploader.upload.return_value = "/output/large_image.png"
            mock_uploader_class.return_value = mock_uploader

            # Mock file size and existence
            mock_exists.return_value = True

            result = await process_generation_job(sample_generation_job, sample_config)

            # Verify file size matches the generated data
            assert result.file_size_bytes == len(large_image_data)
            assert result.metadata["media_size_bytes"] == len(large_image_data)


class TestGenerationWithCloudStorage:
    """Test generation process with cloud storage backends."""

    @pytest.mark.asyncio
    async def test_process_generation_job_with_s3_destination(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test generation job with S3 destination."""
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
            patch("ymago.core.generation.StorageBackendRegistry") as mock_registry,
            patch("ymago.core.generation.aiofiles.os.remove"),
            patch("ymago.core.generation.aiofiles.os.path.exists") as mock_exists,
        ):
            # Mock API call
            mock_generate.return_value = sample_image_bytes

            # Mock temp file creation
            temp_path = Path("/tmp/temp_image.png")
            mock_create_temp.return_value = temp_path

            # Mock cloud storage backend
            mock_backend = AsyncMock()
            mock_backend.upload.return_value = "s3://test-bucket/uploads/image.png"
            mock_registry.create_backend.return_value = mock_backend

            # Mock file operations
            mock_exists.return_value = True

            # Configure cloud storage settings
            sample_config.cloud_storage.aws_access_key_id = "test-key"
            sample_config.cloud_storage.aws_secret_access_key = "test-secret"
            sample_config.cloud_storage.aws_region = "us-east-1"

            result = await process_generation_job(
                sample_generation_job,
                sample_config,
                destination_url="s3://test-bucket/uploads/",
            )

            # Verify cloud storage backend was created and used
            mock_registry.create_backend.assert_called_once_with(
                "s3://test-bucket/uploads/",
                aws_access_key_id="test-key",
                aws_secret_access_key="test-secret",
                aws_region="us-east-1",
            )
            mock_backend.upload.assert_called_once()

            # Verify result metadata indicates cloud storage
            assert result.metadata["storage_backend"] == "cloud"
            assert "job_id" in result.metadata

    @pytest.mark.asyncio
    async def test_process_generation_job_with_gcs_destination(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test generation job with GCS destination."""
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
            patch("ymago.core.generation.StorageBackendRegistry") as mock_registry,
            patch("ymago.core.generation.aiofiles.os.remove"),
            patch("ymago.core.generation.aiofiles.os.path.exists") as mock_exists,
        ):
            # Mock API call
            mock_generate.return_value = sample_image_bytes

            # Mock temp file creation
            temp_path = Path("/tmp/temp_image.png")
            mock_create_temp.return_value = temp_path

            # Mock cloud storage backend
            mock_backend = AsyncMock()
            mock_backend.upload.return_value = "gs://test-bucket/uploads/image.png"
            mock_registry.create_backend.return_value = mock_backend

            # Mock file operations
            mock_exists.return_value = True

            # Configure GCS settings
            sample_config.cloud_storage.gcp_service_account_path = Path(
                "/path/to/service-account.json"
            )

            await process_generation_job(
                sample_generation_job,
                sample_config,
                destination_url="gs://test-bucket/uploads/",
            )

            # Verify cloud storage backend was created and used
            mock_registry.create_backend.assert_called_once_with(
                "gs://test-bucket/uploads/",
                service_account_path="/path/to/service-account.json",
            )
            mock_backend.upload.assert_called_once()

    @pytest.mark.asyncio
    async def test_process_generation_job_with_r2_destination_missing_credentials(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test generation job with R2 destination but missing credentials."""
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
        ):
            # Mock API call
            mock_generate.return_value = sample_image_bytes

            # Mock temp file creation
            temp_path = Path("/tmp/temp_image.png")
            mock_create_temp.return_value = temp_path

            # Configure incomplete R2 settings (missing credentials)
            sample_config.cloud_storage.r2_account_id = "test-account"
            sample_config.cloud_storage.r2_access_key_id = None  # Missing
            sample_config.cloud_storage.r2_secret_access_key = None  # Missing

            with pytest.raises(StorageError, match="R2 storage requires"):
                await process_generation_job(
                    sample_generation_job,
                    sample_config,
                    destination_url="r2://test-bucket/uploads/",
                )


class TestGenerationWithWebhooks:
    """Test generation process with webhook notifications."""

    @pytest.mark.asyncio
    async def test_process_generation_job_with_webhook_success(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test generation job with successful webhook notification."""
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
            patch("ymago.core.generation.LocalStorageUploader") as mock_uploader_class,
            patch(
                "ymago.core.generation.NotificationService"
            ) as mock_notification_class,
            patch("ymago.core.generation.aiofiles.os.remove"),
            patch("ymago.core.generation.aiofiles.os.path.exists") as mock_exists,
        ):
            # Mock API call
            mock_generate.return_value = sample_image_bytes

            # Mock temp file creation
            temp_path = Path("/tmp/temp_image.png")
            mock_create_temp.return_value = temp_path

            # Mock storage uploader
            mock_uploader = AsyncMock()
            mock_uploader.upload.return_value = "/output/test_image.png"
            mock_uploader_class.return_value = mock_uploader

            # Mock notification service
            mock_notification_service = AsyncMock()
            mock_notification_class.return_value = mock_notification_service

            # Mock file operations
            mock_exists.return_value = True

            # Configure webhook settings
            sample_config.webhooks.timeout_seconds = 30
            sample_config.webhooks.retry_attempts = 3
            sample_config.webhooks.retry_backoff_factor = 2.0

            # Create mock session
            mock_session = AsyncMock()

            await process_generation_job(
                sample_generation_job,
                sample_config,
                webhook_url="https://webhook.example.com/notify",
                session=mock_session,
            )

            # Verify notification service was created and used
            mock_notification_class.assert_called_once_with(
                timeout_seconds=30, retry_attempts=3, retry_backoff_factor=2.0
            )
            mock_notification_service.send_notification.assert_called_once()

            # Verify webhook call arguments
            call_args = mock_notification_service.send_notification.call_args
            assert call_args[0][0] == mock_session  # session
            assert (
                call_args[0][1] == "https://webhook.example.com/notify"
            )  # webhook_url

            # Verify payload
            payload = call_args[0][2]
            assert payload.job_status == "success"
            assert payload.output_url == "/output/test_image.png"
            assert payload.processing_time_seconds > 0
            assert payload.file_size_bytes == len(sample_image_bytes)

    @pytest.mark.asyncio
    async def test_process_generation_job_with_webhook_failure_notification(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test generation job failure with webhook notification."""
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
            patch(
                "ymago.core.generation.NotificationService"
            ) as mock_notification_class,
        ):
            # Mock API call to fail
            mock_generate.side_effect = Exception("API error")

            # Mock temp file creation
            temp_path = Path("/tmp/temp_image.png")
            mock_create_temp.return_value = temp_path

            # Mock notification service
            mock_notification_service = AsyncMock()
            mock_notification_class.return_value = mock_notification_service

            # Configure webhook settings
            sample_config.webhooks.timeout_seconds = 30
            sample_config.webhooks.retry_attempts = 3
            sample_config.webhooks.retry_backoff_factor = 2.0

            # Create mock session
            mock_session = AsyncMock()

            with pytest.raises(GenerationError):
                await process_generation_job(
                    sample_generation_job,
                    sample_config,
                    webhook_url="https://webhook.example.com/notify",
                    session=mock_session,
                )

            # Verify failure notification was sent
            mock_notification_service.send_notification.assert_called_once()

            # Verify failure webhook call arguments
            call_args = mock_notification_service.send_notification.call_args
            payload = call_args[0][2]
            assert payload.job_status == "failure"
            assert payload.error_message == "API error"

    @pytest.mark.asyncio
    async def test_process_generation_job_without_webhook_session(
        self, sample_generation_job, sample_config, sample_image_bytes
    ):
        """Test job with webhook URL but no session doesn't send webhook."""
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation._create_temp_file") as mock_create_temp,
            patch("ymago.core.generation.LocalStorageUploader") as mock_uploader_class,
            patch(
                "ymago.core.generation.NotificationService"
            ) as mock_notification_class,
            patch("ymago.core.generation.aiofiles.os.remove"),
            patch("ymago.core.generation.aiofiles.os.path.exists") as mock_exists,
        ):
            # Mock API call
            mock_generate.return_value = sample_image_bytes

            # Mock temp file creation
            temp_path = Path("/tmp/temp_image.png")
            mock_create_temp.return_value = temp_path

            # Mock storage uploader
            mock_uploader = AsyncMock()
            mock_uploader.upload.return_value = "/output/test_image.png"
            mock_uploader_class.return_value = mock_uploader

            # Mock file operations
            mock_exists.return_value = True

            result = await process_generation_job(
                sample_generation_job,
                sample_config,
                webhook_url="https://webhook.example.com/notify",
                session=None,  # No session provided
            )

            # Verify notification service was NOT created
            mock_notification_class.assert_not_called()

            # Verify generation still succeeded
            assert result.file_size_bytes == len(sample_image_bytes)


class TestGenerationParameterForwarding:
    """Test that job parameters reach the API layer."""

    @staticmethod
    async def _run(job: GenerationJob, config, api_function: str) -> AsyncMock:
        with (
            patch(
                f"ymago.core.generation.{api_function}", new_callable=AsyncMock
            ) as mock_generate,
            patch("ymago.core.generation.LocalStorageUploader") as mock_uploader_class,
            patch("ymago.core.generation.write_metadata", new_callable=AsyncMock),
        ):
            mock_generate.return_value = b"media-bytes"
            mock_uploader_class.return_value.upload = AsyncMock(
                return_value="/tmp/output.bin"
            )

            await process_generation_job(job, config)

        return mock_generate

    @pytest.mark.asyncio
    async def test_image_job_forwards_generation_parameters(self, sample_config):
        job = GenerationJob(
            prompt="A red fox",
            seed=7,
            quality="high",
            aspect_ratio="16:9",
            negative_prompt="snow",
            image_model="custom-image-model",
        )

        mock_generate = await self._run(job, sample_config, "generate_image")

        mock_generate.assert_awaited_once_with(
            prompt="A red fox",
            api_key=sample_config.auth.google_api_key,
            model="custom-image-model",
            seed=7,
            quality="high",
            aspect_ratio="16:9",
            negative_prompt="snow",
            source_image=None,
        )

    @pytest.mark.asyncio
    async def test_video_job_forwards_seed_and_supported_aspect_ratio(
        self, sample_config
    ):
        job = GenerationJob(
            prompt="A red fox running",
            media_type="video",
            seed=7,
            aspect_ratio="9:16",
            negative_prompt="snow",
            video_model="custom-video-model",
            duration_seconds=8,
            resolution="1080p",
        )

        mock_generate = await self._run(job, sample_config, "generate_video")

        mock_generate.assert_awaited_once_with(
            prompt="A red fox running",
            api_key=sample_config.auth.google_api_key,
            model="custom-video-model",
            negative_prompt="snow",
            source_image=None,
            seed=7,
            aspect_ratio="9:16",
            resolution="1080p",
            duration_seconds=8,
        )

    @pytest.mark.asyncio
    async def test_video_job_drops_unsupported_aspect_ratio(
        self, sample_config, caplog
    ):
        # "1:1" is the job default, which video models cannot render.
        job = GenerationJob(prompt="A red fox running", media_type="video")

        with caplog.at_level("WARNING", logger="ymago.core.generation"):
            mock_generate = await self._run(job, sample_config, "generate_video")

        assert mock_generate.await_args_list[0].kwargs["aspect_ratio"] is None
        assert "not supported for video" in caplog.text


class FakeCloudUploader:
    """In-memory stand-in for a cloud storage backend."""

    def __init__(self, base_url: str = "s3://test-bucket/uploads") -> None:
        self.base_url = base_url
        self.files: dict[str, bytes] = {}
        self.content_types: dict[str, str] = {}
        self.fail_bytes_upload = False

    async def upload(self, file_path: Path, destination_key: str) -> str:
        self.files[destination_key] = file_path.read_bytes()
        return f"{self.base_url}/{destination_key}"

    async def upload_bytes(
        self, data: bytes, destination_key: str, content_type: str
    ) -> str:
        if self.fail_bytes_upload:
            raise RuntimeError("bucket is read-only")
        self.files[destination_key] = data
        self.content_types[destination_key] = content_type
        return f"{self.base_url}/{destination_key}"


class TestStorageDestinations:
    """Test where media and metadata end up, without mocking the filesystem."""

    @staticmethod
    async def _run_cloud_job(config, uploader: FakeCloudUploader, media: bytes):
        job = GenerationJob(prompt="A red fox", output_filename="fox")
        with (
            patch(
                "ymago.core.generation.generate_image", new_callable=AsyncMock
            ) as mock_generate,
            patch(
                "ymago.core.generation.StorageBackendRegistry.create_backend",
                return_value=uploader,
            ),
        ):
            mock_generate.return_value = media
            return await process_generation_job(
                job, config, destination_url="s3://test-bucket/uploads/"
            )

    @pytest.mark.asyncio
    async def test_cloud_destination_reports_url_and_real_size(
        self, sample_config, sample_image_bytes, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        uploader = FakeCloudUploader()

        result = await self._run_cloud_job(sample_config, uploader, sample_image_bytes)

        assert uploader.files["fox.png"] == sample_image_bytes
        assert result.output_url == "s3://test-bucket/uploads/fox.png"
        assert result.location == "s3://test-bucket/uploads/fox.png"
        assert result.local_path is None
        assert result.file_size_bytes == len(sample_image_bytes)

    @pytest.mark.asyncio
    async def test_cloud_destination_uploads_metadata_sidecar(
        self, sample_config, sample_image_bytes, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        uploader = FakeCloudUploader()

        await self._run_cloud_job(sample_config, uploader, sample_image_bytes)

        sidecar = json.loads(uploader.files["fox.png.json"])
        assert sidecar["prompt"] == "A red fox"
        assert sidecar["generation_parameters"]["file_size_bytes"] == len(
            sample_image_bytes
        )
        assert uploader.content_types["fox.png.json"] == "application/json"
        # Nothing may be written to the working directory for cloud jobs.
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.asyncio
    async def test_cloud_metadata_failure_does_not_fail_the_job(
        self, sample_config, sample_image_bytes, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        uploader = FakeCloudUploader()
        uploader.fail_bytes_upload = True

        result = await self._run_cloud_job(sample_config, uploader, sample_image_bytes)

        assert result.output_url == "s3://test-bucket/uploads/fox.png"
        assert "fox.png.json" not in uploader.files

    @pytest.mark.asyncio
    async def test_cloud_destination_skips_sidecar_when_metadata_disabled(
        self, sample_config, sample_image_bytes, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        sample_config.defaults.enable_metadata = False
        uploader = FakeCloudUploader()

        await self._run_cloud_job(sample_config, uploader, sample_image_bytes)

        assert list(uploader.files) == ["fox.png"]

    @pytest.mark.asyncio
    async def test_local_destination_writes_file_and_sidecar(
        self, sample_config, sample_image_bytes, tmp_path
    ):
        sample_config.defaults.output_path = tmp_path
        job = GenerationJob(prompt="A red fox", output_filename="fox")

        with patch(
            "ymago.core.generation.generate_image", new_callable=AsyncMock
        ) as mock_generate:
            mock_generate.return_value = sample_image_bytes
            result = await process_generation_job(job, sample_config)

        image_path = tmp_path / "fox.png"
        assert image_path.read_bytes() == sample_image_bytes
        assert result.local_path == image_path.resolve()
        assert result.output_url is None
        assert result.location == str(image_path.resolve())
        assert result.file_size_bytes == len(sample_image_bytes)
        sidecar = json.loads((tmp_path / "fox.png.json").read_text())
        assert sidecar["prompt"] == "A red fox"
