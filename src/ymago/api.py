"""
AI service integration for ymago package.

This module integrates with Google's Gen AI SDK through the Interactions API,
which serves both the Nano Banana image models and the Gemini Omni video
models. It provides resilient calls with retry logic and maps SDK failures onto
a small exception hierarchy.
"""

import base64
import binascii
import logging
from typing import Any, Optional

import google.genai as genai
from google.genai.interactions import Interaction
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from .constants import (
    DEFAULT_IMAGE_MODEL,
    DEFAULT_VIDEO_MODEL,
    IMAGE_SIZE_BY_QUALITY,
    MAX_RETRY_ATTEMPTS,
    RETRY_MAX_WAIT,
    RETRY_MULTIPLIER,
    VIDEO_MAX_DURATION_SECONDS,
    VIDEO_MAX_WAIT_TIME,
    VIDEO_MIN_DURATION_SECONDS,
)

# Configure logging for this module
logger = logging.getLogger(__name__)

# Interaction statuses that mean no further output will arrive
_UNSUCCESSFUL_STATUSES = frozenset(
    {"failed", "cancelled", "incomplete", "budget_exceeded"}
)

# HTTP statuses worth retrying besides 429 and the 5xx range
_TRANSIENT_STATUS_CODES = frozenset({408})

_IMAGE_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


class APIError(Exception):
    """Base exception for API-related errors."""

    pass


class QuotaExceededError(APIError):
    """Raised when API quota is exceeded."""

    pass


class InvalidResponseError(APIError):
    """Raised when API returns an invalid response."""

    pass


class NetworkError(APIError):
    """Raised for network-related and other transient errors."""

    pass


def _http_status(exc: Exception) -> Optional[int]:
    """
    Extract the HTTP status code from an SDK exception, if it carries one.

    The Interactions API errors expose ``status_code`` while the rest of the
    SDK exposes ``code``; neither hierarchy shares a public base class, so the
    attribute is read structurally.
    """
    for attribute in ("status_code", "code"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _classify_exception(exc: Exception) -> Exception:
    """
    Classify exceptions into appropriate error types for better handling.

    The HTTP status code is authoritative when present. Message keywords are
    only a fallback for exceptions that carry no status.

    Args:
        exc: The original exception

    Returns:
        Exception: Classified exception
    """
    if isinstance(exc, APIError):
        return exc

    status = _http_status(exc)
    if status is not None:
        if status == 429:
            return QuotaExceededError(f"API quota exceeded: {exc}")
        if status >= 500 or status in _TRANSIENT_STATUS_CODES:
            return NetworkError(f"Transient API error (HTTP {status}): {exc}")
        return APIError(f"API error (HTTP {status}): {exc}")

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return NetworkError(f"Network error: {exc or type(exc).__name__}")

    exc_str = str(exc).lower()

    # Check for quota/rate limit errors
    quota_keywords = ["quota", "rate limit", "too many requests"]
    if any(keyword in exc_str for keyword in quota_keywords):
        return QuotaExceededError(f"API quota exceeded: {exc}")

    # Check for network errors
    if any(keyword in exc_str for keyword in ["network", "connection", "timeout"]):
        return NetworkError(f"Network error: {exc}")

    # Check for invalid response errors
    if any(keyword in exc_str for keyword in ["invalid", "malformed", "parse"]):
        return InvalidResponseError(f"Invalid API response: {exc}")

    # Default to generic API error
    return APIError(f"API error: {exc}")


def _detect_image_mime_type(data: bytes) -> str:
    """
    Detect the MIME type of image bytes from their file signature.

    Args:
        data: Raw image bytes

    Returns:
        str: Detected MIME type, falling back to ``image/png``
    """
    for signature, mime_type in _IMAGE_SIGNATURES:
        if data.startswith(signature):
            return mime_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _validate_request(prompt: str, api_key: str) -> None:
    """Reject requests that can never succeed before calling the API."""
    if not prompt.strip():
        raise ValueError("Prompt cannot be empty")

    if not api_key.strip():
        raise ValueError("API key cannot be empty")


def _build_input(
    prompt: str,
    negative_prompt: Optional[str],
    source_image: Optional[bytes],
) -> str | list[dict[str, str]]:
    """
    Build the interaction input from a prompt and an optional source image.

    The models take no dedicated negative-prompt parameter, so the guidance is
    folded into the prompt text.
    """
    text = prompt.strip()
    if negative_prompt and negative_prompt.strip():
        text += f" (avoid: {negative_prompt.strip()})"

    if not source_image:
        return text

    return [
        {"type": "text", "text": text},
        {
            "type": "image",
            "data": base64.b64encode(source_image).decode("ascii"),
            "mime_type": _detect_image_mime_type(source_image),
        },
    ]


async def _create_interaction(api_key: str, **request: Any) -> Interaction:
    """
    Run a single non-streaming interaction and return it.

    A client is created per call and always closed, so no connection outlives
    the request.
    """
    client = genai.Client(api_key=api_key)
    try:
        interaction = await client.aio.interactions.create(**request)
    finally:
        await client.aio.aclose()

    if not isinstance(interaction, Interaction):
        raise InvalidResponseError(
            f"Unexpected API response of type {type(interaction).__name__}"
        )
    return interaction


def _describe_errors(interaction: Interaction) -> str:
    """Summarise the errors reported on an interaction."""
    messages = [
        ": ".join(part for part in (error.code, error.message) if part)
        for error in interaction.errors or []
    ]
    return "; ".join(message for message in messages if message)


def _extract_media(interaction: Interaction, media_type: str) -> bytes:
    """
    Extract the generated image or video bytes from a finished interaction.

    Args:
        interaction: The interaction returned by the API
        media_type: Either ``"image"`` or ``"video"``

    Returns:
        bytes: Decoded media data

    Raises:
        APIError: If the interaction did not complete successfully
        InvalidResponseError: If the interaction holds no usable media
    """
    if interaction.status in _UNSUCCESSFUL_STATUSES:
        details = _describe_errors(interaction) or "no details provided"
        raise APIError(
            f"Generation ended with status '{interaction.status}': {details}"
        )

    content = (
        interaction.output_video if media_type == "video" else interaction.output_image
    )
    encoded = content.data if content is not None else None
    if not encoded:
        # A text-only answer is usually the model explaining a refusal.
        explanation = (interaction.output_text or "").strip()
        suffix = f" (model said: {explanation[:200]})" if explanation else ""
        raise InvalidResponseError(
            f"No {media_type} data found in API response{suffix}"
        )

    try:
        media_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as e:
        raise InvalidResponseError(
            f"Failed to decode base64 {media_type} data: {e}"
        ) from e

    if not media_bytes:
        raise InvalidResponseError(f"{media_type.capitalize()} data is empty")

    return media_bytes


def _resolve_image_size(
    quality: Optional[str], image_size: Optional[str]
) -> Optional[str]:
    """Pick the output size: an explicit size wins over the quality preset."""
    if image_size:
        return image_size
    if quality is None:
        return None
    if quality not in IMAGE_SIZE_BY_QUALITY:
        supported = ", ".join(IMAGE_SIZE_BY_QUALITY)
        raise ValueError(f"Unsupported quality '{quality}'. Supported: {supported}")
    return IMAGE_SIZE_BY_QUALITY[quality]


@retry(
    wait=wait_random_exponential(multiplier=RETRY_MULTIPLIER, max=RETRY_MAX_WAIT),
    stop=stop_after_attempt(MAX_RETRY_ATTEMPTS),
    retry=retry_if_exception_type((NetworkError, QuotaExceededError)),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
async def generate_image(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_IMAGE_MODEL,
    negative_prompt: Optional[str] = None,
    source_image: Optional[bytes] = None,
    *,
    seed: Optional[int] = None,
    quality: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    image_size: Optional[str] = None,
) -> bytes:
    """
    Generate an image from a text prompt using a Nano Banana image model.

    This function includes comprehensive retry logic with exponential backoff
    for handling rate limits and transient failures.

    Args:
        prompt: Text prompt for image generation
        api_key: Google Gen AI API key
        model: AI model to use for generation
        negative_prompt: Text describing what not to include
        source_image: Optional source image bytes for image editing
        seed: Seed for reproducible generation
        quality: Quality preset (draft, standard, high). ``high`` requests a
            4K image; the other presets use the model's default size.
        aspect_ratio: Aspect ratio of the image, e.g. ``16:9``
        image_size: Explicit output size (e.g. ``2K``, ``4K``, ``8K``),
            overriding the quality preset

    Returns:
        bytes: Generated PNG image data

    Raises:
        QuotaExceededError: When API quota is exceeded
        InvalidResponseError: When API returns invalid response
        NetworkError: For network-related and transient server issues
        APIError: For other API errors
        ValueError: For invalid parameters
    """
    _validate_request(prompt, api_key)

    # ymago stores images as PNG, so ask for that encoding explicitly.
    response_format: dict[str, str] = {"type": "image", "mime_type": "image/png"}
    if aspect_ratio:
        response_format["aspect_ratio"] = aspect_ratio
    resolved_size = _resolve_image_size(quality, image_size)
    if resolved_size:
        response_format["image_size"] = resolved_size

    request: dict[str, Any] = {
        "model": model,
        "input": _build_input(prompt, negative_prompt, source_image),
        "response_format": response_format,
    }
    if seed is not None:
        request["generation_config"] = {"seed": seed}

    # Log the generation attempt (without sensitive data)
    logger.info(f"Generating image with model {model}, prompt length: {len(prompt)}")

    try:
        interaction = await _create_interaction(api_key, **request)
        image_bytes = _extract_media(interaction, "image")
    except Exception as exc:
        classified_exc = _classify_exception(exc)
        logger.error(f"Image generation failed: {classified_exc}")
        raise classified_exc from exc

    logger.info(f"Successfully generated image, size: {len(image_bytes)} bytes")
    return image_bytes


@retry(
    wait=wait_random_exponential(multiplier=RETRY_MULTIPLIER, max=RETRY_MAX_WAIT),
    stop=stop_after_attempt(MAX_RETRY_ATTEMPTS),
    retry=retry_if_exception_type((NetworkError, QuotaExceededError)),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
async def generate_video(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_VIDEO_MODEL,
    negative_prompt: Optional[str] = None,
    source_image: Optional[bytes] = None,
    *,
    seed: Optional[int] = None,
    aspect_ratio: Optional[str] = None,
    resolution: Optional[str] = None,
    duration_seconds: Optional[int] = None,
) -> bytes:
    """
    Generate a video from a text prompt using a Gemini Omni video model.

    The API renders the clip within a single request, which can take several
    minutes. This function includes retry logic with exponential backoff for
    handling rate limits and transient failures.

    Args:
        prompt: Text prompt for video generation
        api_key: Google Gen AI API key
        model: AI model to use for video generation
        negative_prompt: Text describing what not to include
        source_image: Optional source image bytes for image-to-video
        seed: Seed for reproducible generation
        aspect_ratio: Aspect ratio of the video (``16:9`` or ``9:16``)
        resolution: Output resolution (``360p``, ``720p``, ``1080p``, ``4k``)
        duration_seconds: Clip length in whole seconds (3-15)

    Returns:
        bytes: Generated MP4 video data

    Raises:
        QuotaExceededError: When API quota is exceeded
        InvalidResponseError: When API returns invalid response
        NetworkError: For network-related and transient server issues
        APIError: For other API errors
        ValueError: For invalid parameters
    """
    _validate_request(prompt, api_key)

    response_format: dict[str, str] = {"type": "video"}
    if aspect_ratio:
        response_format["aspect_ratio"] = aspect_ratio
    if resolution:
        response_format["resolution"] = resolution
    if duration_seconds is not None:
        if not (
            VIDEO_MIN_DURATION_SECONDS <= duration_seconds <= VIDEO_MAX_DURATION_SECONDS
        ):
            raise ValueError(
                f"duration_seconds must be between {VIDEO_MIN_DURATION_SECONDS} "
                f"and {VIDEO_MAX_DURATION_SECONDS}"
            )
        response_format["duration"] = f"{duration_seconds}s"

    request: dict[str, Any] = {
        "model": model,
        "input": _build_input(prompt, negative_prompt, source_image),
        "response_format": response_format,
        "timeout": VIDEO_MAX_WAIT_TIME,
    }
    if seed is not None:
        request["generation_config"] = {"seed": seed}

    # Log the generation attempt (without sensitive data)
    logger.info(f"Generating video with model {model}, prompt length: {len(prompt)}")

    try:
        interaction = await _create_interaction(api_key, **request)
        video_bytes = _extract_media(interaction, "video")
    except Exception as exc:
        classified_exc = _classify_exception(exc)
        logger.error(f"Video generation failed: {classified_exc}")
        raise classified_exc from exc

    logger.info(f"Successfully generated video, size: {len(video_bytes)} bytes")
    return video_bytes


async def validate_api_key(api_key: str) -> bool:
    """
    Validate an API key with a free metadata request.

    The key is checked by listing a single model, so validation never spends
    generation quota.

    Args:
        api_key: The API key to validate

    Returns:
        bool: True if the API key is valid, False otherwise
    """
    if not api_key.strip():
        return False

    client = genai.Client(api_key=api_key)
    try:
        await client.aio.models.list(config={"page_size": 1})
        return True
    except Exception as e:
        logger.warning(f"API key validation failed: {_classify_exception(e)}")
        return False
    finally:
        await client.aio.aclose()
