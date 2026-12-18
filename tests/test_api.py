"""
Tests for ymago AI service integration.

These tests exercise the Google GenAI Interactions API integration: request
construction, response decoding, error classification and retry behaviour.
Responses are built from the SDK's real ``Interaction`` model so the tests
break if the SDK contract changes.
"""

import base64
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai.interactions import Interaction

from ymago.api import (
    APIError,
    InvalidResponseError,
    NetworkError,
    QuotaExceededError,
    _classify_exception,
    _detect_image_mime_type,
    generate_image,
    generate_video,
    validate_api_key,
)
from ymago.constants import (
    DEFAULT_IMAGE_MODEL,
    DEFAULT_VIDEO_MODEL,
    VIDEO_MAX_WAIT_TIME,
)

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"png-payload"
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"jpeg-payload"
WEBP_BYTES = b"RIFF\x00\x00\x00\x00WEBP" + b"webp-payload"
VIDEO_BYTES = b"\x00\x00\x00\x18ftypmp42" + b"video-payload"


def make_interaction(
    *,
    media_type: Optional[str] = None,
    data: Optional[bytes] = None,
    raw_data: Optional[str] = None,
    text: Optional[str] = None,
    status: str = "completed",
    errors: Optional[list[dict[str, str]]] = None,
) -> Interaction:
    """Build a real SDK ``Interaction`` the way the API would return it."""
    content: list[dict[str, Any]] = []
    if text is not None:
        content.append({"type": "text", "text": text})
    if media_type is not None:
        encoded = raw_data
        if encoded is None and data is not None:
            encoded = base64.b64encode(data).decode("ascii")
        mime = "image/png" if media_type == "image" else "video/mp4"
        block: dict[str, Any] = {"type": media_type, "mime_type": mime}
        if encoded is not None:
            block["data"] = encoded
        content.append(block)

    payload: dict[str, Any] = {"id": "interaction-123", "status": status}
    if content:
        payload["steps"] = [{"type": "model_output", "content": content}]
    if errors:
        payload["errors"] = errors
    return Interaction.model_validate(payload)


class FakeStatusError(Exception):
    """Mimics the SDK's HTTP status errors, which expose ``status_code``."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@pytest.fixture
def genai_client():
    """Patch ``genai.Client`` and expose the mocked client instance."""
    with patch("ymago.api.genai.Client") as client_class:
        client = MagicMock()
        client.aio.interactions.create = AsyncMock()
        client.aio.models.list = AsyncMock()
        client.aio.aclose = AsyncMock()
        client_class.return_value = client
        client.client_class = client_class
        yield client


@pytest.fixture
def no_retry_wait():
    """Make tenacity retries instantaneous."""
    with patch("asyncio.sleep", new_callable=AsyncMock):
        yield


def create_kwargs(client: MagicMock) -> dict[str, Any]:
    """Return the keyword arguments of the single interactions.create call."""
    client.aio.interactions.create.assert_awaited_once()
    kwargs: dict[str, Any] = client.aio.interactions.create.await_args.kwargs
    return kwargs


class TestExceptionClassification:
    """Test the _classify_exception function."""

    def test_classify_quota_exceeded_error(self):
        exc = Exception("API quota exceeded for this request")
        classified = _classify_exception(exc)
        assert isinstance(classified, QuotaExceededError)
        assert "API quota exceeded" in str(classified)

    def test_classify_rate_limit_error(self):
        exc = Exception("Rate limit exceeded, please try again later")
        assert isinstance(_classify_exception(exc), QuotaExceededError)

    def test_classify_network_error(self):
        exc = Exception("Network connection failed")
        classified = _classify_exception(exc)
        assert isinstance(classified, NetworkError)
        assert "Network error" in str(classified)

    def test_classify_invalid_response_error(self):
        exc = Exception("Invalid JSON response from server")
        classified = _classify_exception(exc)
        assert isinstance(classified, InvalidResponseError)
        assert "Invalid API response" in str(classified)

    def test_classify_generic_api_error(self):
        exc = Exception("Unknown API error occurred")
        classified = _classify_exception(exc)
        assert type(classified) is APIError
        assert "API error" in str(classified)

    def test_status_429_is_quota_error(self):
        classified = _classify_exception(FakeStatusError("slow down", 429))
        assert isinstance(classified, QuotaExceededError)

    @pytest.mark.parametrize("status_code", [408, 500, 502, 503, 504])
    def test_transient_status_codes_are_retryable(self, status_code: int):
        classified = _classify_exception(FakeStatusError("oops", status_code))
        assert isinstance(classified, NetworkError)

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404])
    def test_client_status_codes_are_not_retryable(self, status_code: int):
        # The message contains retry-ish keywords on purpose: the HTTP status
        # is authoritative and must win over keyword matching.
        exc = FakeStatusError("invalid request, check your network quota", status_code)
        assert type(_classify_exception(exc)) is APIError

    def test_legacy_sdk_error_code_attribute_is_used(self):
        exc = Exception("resource exhausted")
        exc.code = 429  # type: ignore[attr-defined]
        assert isinstance(_classify_exception(exc), QuotaExceededError)

    @pytest.mark.parametrize("exc", [TimeoutError(), ConnectionResetError("reset")])
    def test_builtin_transport_errors_are_network_errors(self, exc: Exception):
        assert isinstance(_classify_exception(exc), NetworkError)

    def test_already_classified_errors_pass_through_unchanged(self):
        exc = InvalidResponseError("No image data found in API response")
        assert _classify_exception(exc) is exc


class TestDetectImageMimeType:
    """Test MIME sniffing for source images."""

    @pytest.mark.parametrize(
        ("data", "expected"),
        [
            (PNG_BYTES, "image/png"),
            (JPEG_BYTES, "image/jpeg"),
            (WEBP_BYTES, "image/webp"),
            (b"GIF89a....", "image/gif"),
            (b"unknown-bytes", "image/png"),
        ],
    )
    def test_detects_mime_type(self, data: bytes, expected: str):
        assert _detect_image_mime_type(data) == expected


class TestGenerateImage:
    """Test the generate_image async function."""

    @pytest.mark.asyncio
    async def test_returns_decoded_image_bytes(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="image", data=PNG_BYTES
        )

        result = await generate_image(prompt="Test prompt", api_key="test_api_key")

        assert result == PNG_BYTES
        genai_client.client_class.assert_called_once_with(api_key="test_api_key")

    @pytest.mark.asyncio
    async def test_defaults_to_latest_nano_banana_model(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="image", data=PNG_BYTES
        )

        await generate_image(prompt="  Test prompt  ", api_key="key")

        kwargs = create_kwargs(genai_client)
        assert kwargs["model"] == DEFAULT_IMAGE_MODEL == "gemini-nano-banana-3"
        assert kwargs["input"] == "Test prompt"
        assert kwargs["response_format"] == {"type": "image", "mime_type": "image/png"}
        assert "generation_config" not in kwargs

    @pytest.mark.asyncio
    async def test_generation_parameters_are_sent(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="image", data=PNG_BYTES
        )

        await generate_image(
            prompt="Test prompt",
            api_key="key",
            model="test-model",
            seed=42,
            quality="high",
            aspect_ratio="16:9",
        )

        kwargs = create_kwargs(genai_client)
        assert kwargs["model"] == "test-model"
        assert kwargs["generation_config"] == {"seed": 42}
        assert kwargs["response_format"] == {
            "type": "image",
            "mime_type": "image/png",
            "aspect_ratio": "16:9",
            "image_size": "4K",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("quality", ["draft", "standard", None])
    async def test_non_high_quality_uses_model_default_size(
        self, genai_client: MagicMock, quality: Optional[str]
    ):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="image", data=PNG_BYTES
        )

        await generate_image(prompt="Test prompt", api_key="key", quality=quality)

        assert "image_size" not in create_kwargs(genai_client)["response_format"]

    @pytest.mark.asyncio
    async def test_explicit_image_size_overrides_quality(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="image", data=PNG_BYTES
        )

        await generate_image(
            prompt="Test prompt", api_key="key", quality="high", image_size="2K"
        )

        assert create_kwargs(genai_client)["response_format"]["image_size"] == "2K"

    @pytest.mark.asyncio
    async def test_unknown_quality_raises_value_error(self, genai_client: MagicMock):
        with pytest.raises(ValueError, match="Unsupported quality"):
            await generate_image(prompt="Test prompt", api_key="key", quality="ultra")
        genai_client.aio.interactions.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_negative_prompt_is_appended(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="image", data=PNG_BYTES
        )

        await generate_image(
            prompt="A forest", api_key="key", negative_prompt=" cars, buildings "
        )

        assert create_kwargs(genai_client)["input"] == (
            "A forest (avoid: cars, buildings)"
        )

    @pytest.mark.asyncio
    async def test_source_image_is_sent_with_detected_mime_type(
        self, genai_client: MagicMock
    ):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="image", data=PNG_BYTES
        )

        await generate_image(
            prompt="Make it night", api_key="key", source_image=JPEG_BYTES
        )

        assert create_kwargs(genai_client)["input"] == [
            {"type": "text", "text": "Make it night"},
            {
                "type": "image",
                "data": base64.b64encode(JPEG_BYTES).decode("ascii"),
                "mime_type": "image/jpeg",
            },
        ]

    @pytest.mark.asyncio
    async def test_client_is_closed_after_success(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="image", data=PNG_BYTES
        )

        await generate_image(prompt="Test prompt", api_key="key")

        genai_client.aio.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_client_is_closed_after_failure(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.side_effect = FakeStatusError("bad", 400)

        with pytest.raises(APIError):
            await generate_image(prompt="Test prompt", api_key="key")

        genai_client.aio.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_empty_prompt_raises_error(self):
        with pytest.raises(ValueError, match="Prompt cannot be empty"):
            await generate_image(prompt="", api_key="test_api_key")

    @pytest.mark.asyncio
    async def test_empty_api_key_raises_error(self):
        with pytest.raises(ValueError, match="API key cannot be empty"):
            await generate_image(prompt="Test prompt", api_key="")

    @pytest.mark.asyncio
    async def test_failed_interaction_raises_api_error(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction(
            status="failed",
            errors=[{"code": "SAFETY", "message": "Blocked by safety policies"}],
        )

        with pytest.raises(APIError, match="failed.*Blocked by safety policies"):
            await generate_image(prompt="Test prompt", api_key="key")

    @pytest.mark.asyncio
    async def test_text_only_response_raises_invalid_response(
        self, genai_client: MagicMock
    ):
        genai_client.aio.interactions.create.return_value = make_interaction(
            text="I can't generate that image."
        )

        with pytest.raises(
            InvalidResponseError,
            match="No image data found in API response.*I can't generate that image",
        ):
            await generate_image(prompt="Test prompt", api_key="key")

    @pytest.mark.asyncio
    async def test_image_without_inline_data_raises_invalid_response(
        self, genai_client: MagicMock
    ):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="image"
        )

        with pytest.raises(InvalidResponseError, match="No image data found"):
            await generate_image(prompt="Test prompt", api_key="key")

    @pytest.mark.asyncio
    async def test_invalid_base64_raises_invalid_response(
        self, genai_client: MagicMock
    ):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="image", raw_data="invalid_base64_data!"
        )

        with pytest.raises(
            InvalidResponseError, match="Failed to decode base64 image data"
        ):
            await generate_image(prompt="Test prompt", api_key="key")

    @pytest.mark.asyncio
    async def test_unexpected_response_type_raises_invalid_response(
        self, genai_client: MagicMock
    ):
        genai_client.aio.interactions.create.return_value = object()

        with pytest.raises(InvalidResponseError, match="Unexpected API response"):
            await generate_image(prompt="Test prompt", api_key="key")

    @pytest.mark.asyncio
    async def test_retries_transient_errors_then_succeeds(
        self, genai_client: MagicMock, no_retry_wait: None
    ):
        genai_client.aio.interactions.create.side_effect = [
            FakeStatusError("unavailable", 503),
            FakeStatusError("rate limited", 429),
            make_interaction(media_type="image", data=PNG_BYTES),
        ]

        result = await generate_image(prompt="Test prompt", api_key="key")

        assert result == PNG_BYTES
        assert genai_client.aio.interactions.create.await_count == 3

    @pytest.mark.asyncio
    async def test_does_not_retry_client_errors(
        self, genai_client: MagicMock, no_retry_wait: None
    ):
        genai_client.aio.interactions.create.side_effect = FakeStatusError(
            "API key not valid", 400
        )

        with pytest.raises(APIError, match="API key not valid"):
            await generate_image(prompt="Test prompt", api_key="key")

        assert genai_client.aio.interactions.create.await_count == 1


class TestGenerateVideo:
    """Test the generate_video function."""

    @pytest.mark.asyncio
    async def test_returns_decoded_video_bytes(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="video", data=VIDEO_BYTES
        )

        result = await generate_video(prompt="A cat playing", api_key="test_key")

        assert result == VIDEO_BYTES
        kwargs = create_kwargs(genai_client)
        assert kwargs["model"] == DEFAULT_VIDEO_MODEL == "gemini-omni-1.2-flash"
        assert kwargs["input"] == "A cat playing"
        assert kwargs["response_format"] == {"type": "video"}
        assert kwargs["timeout"] == VIDEO_MAX_WAIT_TIME
        assert "generation_config" not in kwargs
        genai_client.aio.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_video_parameters_are_sent(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="video", data=VIDEO_BYTES
        )

        await generate_video(
            prompt="A cat playing",
            api_key="key",
            model="custom-video-model",
            negative_prompt="dogs",
            seed=7,
            aspect_ratio="9:16",
            resolution="1080p",
            duration_seconds=8,
        )

        kwargs = create_kwargs(genai_client)
        assert kwargs["model"] == "custom-video-model"
        assert kwargs["input"] == "A cat playing (avoid: dogs)"
        assert kwargs["generation_config"] == {"seed": 7}
        assert kwargs["response_format"] == {
            "type": "video",
            "aspect_ratio": "9:16",
            "resolution": "1080p",
            "duration": "8s",
        }

    @pytest.mark.asyncio
    async def test_source_image_is_sent_for_image_to_video(
        self, genai_client: MagicMock
    ):
        genai_client.aio.interactions.create.return_value = make_interaction(
            media_type="video", data=VIDEO_BYTES
        )

        await generate_video(
            prompt="Animate this", api_key="key", source_image=PNG_BYTES
        )

        assert create_kwargs(genai_client)["input"] == [
            {"type": "text", "text": "Animate this"},
            {
                "type": "image",
                "data": base64.b64encode(PNG_BYTES).decode("ascii"),
                "mime_type": "image/png",
            },
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("duration", [0, 2, 16])
    async def test_out_of_range_duration_raises_value_error(
        self, genai_client: MagicMock, duration: int
    ):
        with pytest.raises(ValueError, match="duration_seconds must be between"):
            await generate_video(
                prompt="A cat playing", api_key="key", duration_seconds=duration
            )
        genai_client.aio.interactions.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_video_raises_invalid_response(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction()

        with pytest.raises(InvalidResponseError, match="No video data found"):
            await generate_video(prompt="A cat playing", api_key="key")

    @pytest.mark.asyncio
    async def test_failed_interaction_raises_api_error(self, genai_client: MagicMock):
        genai_client.aio.interactions.create.return_value = make_interaction(
            status="failed", errors=[{"code": "INTERNAL", "message": "render crashed"}]
        )

        with pytest.raises(APIError, match="failed.*render crashed"):
            await generate_video(prompt="A cat playing", api_key="key")

    @pytest.mark.asyncio
    async def test_empty_prompt_raises_error(self):
        with pytest.raises(ValueError, match="Prompt cannot be empty"):
            await generate_video(prompt="", api_key="test_key")

    @pytest.mark.asyncio
    async def test_empty_api_key_raises_error(self):
        with pytest.raises(ValueError, match="API key cannot be empty"):
            await generate_video(prompt="A cat playing", api_key="")


class TestValidateApiKey:
    """Test the validate_api_key function."""

    @pytest.mark.asyncio
    async def test_valid_key_lists_models_without_generating(
        self, genai_client: MagicMock
    ):
        assert await validate_api_key("valid_api_key") is True

        genai_client.client_class.assert_called_once_with(api_key="valid_api_key")
        genai_client.aio.models.list.assert_awaited_once_with(config={"page_size": 1})
        genai_client.aio.interactions.create.assert_not_awaited()
        genai_client.aio.aclose.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_rejected_key_returns_false(self, genai_client: MagicMock):
        genai_client.aio.models.list.side_effect = FakeStatusError(
            "API key not valid", 400
        )

        assert await validate_api_key("invalid_api_key") is False

    @pytest.mark.asyncio
    async def test_blank_key_returns_false_without_calling_api(
        self, genai_client: MagicMock
    ):
        assert await validate_api_key("   ") is False
        genai_client.client_class.assert_not_called()
