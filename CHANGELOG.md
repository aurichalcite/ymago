# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Changed
- **Breaking:** generation now uses the Google Gen AI Interactions API
  (`google-genai` 3.x) instead of `generate_content` / `generate_videos`
- **Breaking:** the default image model is `gemini-nano-banana-3` (Nano Banana 3);
  `gemini-2.5-flash-image-preview` has been shut down by Google
- **Breaking:** the default video model is `gemini-omni-1.2-flash` (Gemini Omni);
  Veo models were retired from the Gemini Developer API. Video aspect ratios are
  limited to `16:9` and `9:16`
- **Breaking:** Python 3.10 is no longer supported (required by `google-genai` 3.x);
  Python 3.14 is now tested
- **Breaking:** `ymago.api.generate_image` takes explicit keyword-only `seed`,
  `quality`, `aspect_ratio` and `image_size` parameters instead of `**params`
- `ymago.api.validate_api_key` lists models instead of generating an image, so it
  no longer spends generation quota
- API errors are classified by HTTP status code: 429 and transient 408/5xx
  responses are retried, other client errors fail immediately
- All dependencies raised to their latest releases; `tomli` replaced by the
  standard library `tomllib`

### Added
- `--duration` and `--resolution` options for `ymago video generate`, plus
  `duration_seconds` / `resolution` batch fields
- Image `aspect_ratio` and `quality` are now sent to the model (`high` requests 4K)
- Video `seed`, `aspect_ratio` and negative prompts are now sent to the model
- Source images are sent with their real MIME type (PNG, JPEG, WebP, GIF)

### Fixed
- Cloud destinations (`s3://`, `gs://`, `r2://`) no longer treat the uploaded
  object's URL as a local path: the file size comes from the generated media, the
  metadata sidecar is uploaded next to the media instead of being written into a
  stray `s3:/…` directory in the working directory, and results report the real URL
- `GenerationResult` gains `output_url` and `location`; `local_path` is now `None`
  for cloud uploads (**breaking** for code that assumed it was always set)
- Errors raised while decoding a response keep their specific type instead of
  being re-wrapped as a generic `APIError`

## 2025-09-15 - 0.1.2

### Added
- Initial release of ymago
- Image generation with Google Gemini models
- Video generation with Google Veo models
- CLI interface with rich output
- Async architecture for high performance
- Configurable via TOML files and environment variables
- Cloud Integration: Cloudflare R2,  Google Cloud Storage or AWS S3
- Webhook Notifications