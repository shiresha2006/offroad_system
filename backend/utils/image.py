"""
backend/utils/image.py
-----------------------
Image processing utilities used across the backend.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from config.settings import settings

logger = logging.getLogger(__name__)


class InvalidImageError(ValueError):
    """Raised when an uploaded file cannot be decoded as an image."""


def load_image_from_bytes(data: bytes) -> Image.Image:
    """
    Decode raw bytes into a PIL Image.

    Raises
    ------
    InvalidImageError
        If the bytes cannot be decoded as an image.
    """
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, Exception) as exc:
        raise InvalidImageError(f"Cannot decode image: {exc}") from exc


def load_image_from_b64(b64_string: str) -> Image.Image:
    """
    Decode a base64-encoded image (with or without a data-URI prefix).

    Raises
    ------
    InvalidImageError
        If the string cannot be decoded.
    """
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64_string)
    except Exception as exc:
        raise InvalidImageError(f"Invalid base64 data: {exc}") from exc
    return load_image_from_bytes(raw)


def image_to_b64_png(image: Image.Image) -> str:
    """Encode a PIL Image as a base64 PNG data URI."""
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def validate_extension(filename: str) -> None:
    """
    Raise ``InvalidImageError`` if *filename* has a disallowed extension.
    """
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise InvalidImageError(
            f"File type '{ext}' is not supported. "
            f"Allowed types: {', '.join(sorted(settings.allowed_extensions))}"
        )
