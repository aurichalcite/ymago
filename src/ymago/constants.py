"""
Global constants for the ymago package.

This module centralizes all constant values used throughout the application
to ensure consistency and ease of maintenance.
"""

# Default AI models for generation
# Image generation defaults to the latest Nano Banana model. Other models
# served by the Interactions API (e.g. "gemini-nano-banana-2.1",
# "gemini-3-pro-image", "gemini-3.1-flash-lite-image") can be selected via
# configuration or the --model option.
DEFAULT_IMAGE_MODEL = "gemini-nano-banana-3"
# Veo was retired from the Gemini Developer API; Gemini Omni is its successor.
DEFAULT_VIDEO_MODEL = "gemini-omni-1.2-flash"

# Output size requested for each quality level. ``None`` leaves the choice to
# the model (1K for Nano Banana models), which keeps cost predictable and works
# with models that do not accept an explicit size.
IMAGE_SIZE_BY_QUALITY: dict[str, str | None] = {
    "draft": None,
    "standard": None,
    "high": "4K",
}

# Aspect ratios accepted by the video models
SUPPORTED_VIDEO_ASPECT_RATIOS = ("16:9", "9:16")

# Output resolutions accepted by the video models
SUPPORTED_VIDEO_RESOLUTIONS = ("360p", "720p", "1080p", "4k")

# Video clip length limits accepted by the video models (seconds)
VIDEO_MIN_DURATION_SECONDS = 3
VIDEO_MAX_DURATION_SECONDS = 15

# API retry configuration
MAX_RETRY_ATTEMPTS = 5
RETRY_MAX_WAIT = 60  # seconds
RETRY_MULTIPLIER = 1

# Video generation is a single long-running request; this is its timeout
VIDEO_MAX_WAIT_TIME = 600  # 10 minutes

# File size limits
MAX_IMAGE_SIZE = 50 * 1024 * 1024  # 50MB
MAX_PROMPT_LENGTH = 2000
MAX_NEGATIVE_PROMPT_LENGTH = 1000

# Supported formats
SUPPORTED_IMAGE_FORMATS = (".png", ".jpg", ".jpeg", ".webp")
SUPPORTED_VIDEO_FORMATS = (".mp4", ".webm")

# Rate limiting information (for documentation)
API_RATE_LIMITS = {
    "requests_per_minute": 60,
    "requests_per_day": 1500,
    "retry_after_429": "Automatic exponential backoff (1-60 seconds)",
}
