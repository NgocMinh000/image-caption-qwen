"""Decode a normalized image record."""

import base64
import io

from PIL import Image


def png_bytes(url):
    """The exact normalized PNG bytes (hashed as normalized_sha256), without re-encoding."""
    return base64.b64decode(url.split(",", 1)[1])


def decode(url):
    with Image.open(io.BytesIO(png_bytes(url))) as image:
        return image.convert("RGB")
