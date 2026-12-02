"""Image normalization and shared errors for region captioning."""

import base64
import hashlib
import io
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

NORMALIZATION = (
    "exif-transpose; 16bit-scaled-to-8bit; alpha-on-white; RGB; lossless-PNG; no-crop-no-resize-v2"
)


class CaptionSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CAPTION_", extra="ignore")
    # Detectors and Qwen downsample anyway; allow 48-50 MP phone/camera photos.
    max_upload_bytes: int = Field(default=50 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    max_source_pixels: int = Field(default=50_000_000, ge=784, le=50_000_000)


def to_8bit(image):
    """Scale integer modes ("I;16", "I") to 8 bits.

    PIL's convert() clips these to 0-255 instead of scaling, which turns a 16-bit
    grayscale photo almost entirely white.
    """
    if not image.mode.startswith("I"):
        return image
    import numpy as np

    values = np.asarray(image).astype(np.int64).clip(min=0)
    top = max(65535, int(values.max())) if values.size else 65535
    scaled = (values * 255 + top // 2) // top
    return Image.fromarray(scaled.astype(np.uint8))


class CaptionError(Exception):
    def __init__(self, code: str, **details):
        self.code, self.details = code, details
        super().__init__(details.get("message", code))


def prepare_image(data: bytes, settings: CaptionSettings) -> tuple[str, dict]:
    if not data:
        raise CaptionError("empty_image")
    if len(data) > settings.max_upload_bytes:
        raise CaptionError("image_too_large")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise CaptionError("unsupported_image_format")
                if source.width * source.height > settings.max_source_pixels:
                    raise CaptionError("image_pixel_limit_exceeded")
                if getattr(source, "n_frames", 1) != 1:
                    raise CaptionError("animated_image_not_supported")
                metadata = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "format": source.format,
                    "bytes": len(data),
                    "source_width": source.width,
                    "source_height": source.height,
                }
                source.load()
                oriented = to_8bit(ImageOps.exif_transpose(source))
                rgba = oriented.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                normalized = Image.alpha_composite(background, rgba).convert("RGB")
                output = io.BytesIO()
                # A fresh image excludes embedded EXIF, ICC and text metadata.
                clean = Image.new("RGB", normalized.size)
                clean.paste(normalized)
                clean.save(output, format="PNG")
                encoded = output.getvalue()
                metadata.update(
                    width=clean.width,
                    height=clean.height,
                    normalized_sha256=hashlib.sha256(encoded).hexdigest(),
                    normalization=NORMALIZATION,
                )
                return "data:image/png;base64," + base64.b64encode(encoded).decode(), metadata
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise CaptionError("image_pixel_limit_exceeded") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise CaptionError("invalid_image") from exc
