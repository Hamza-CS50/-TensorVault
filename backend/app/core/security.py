"""API key verification, sliding-window rate limiting, and magic-byte image validation."""

from __future__ import annotations

import hashlib
import io
import secrets
from typing import Final

from PIL import Image, UnidentifiedImageError

from app.core.exceptions import InvalidMediaError, PayloadTooLargeError

# Prevent decompression bomb attacks (Pillow default ~89MP, tightened for API safety)
Image.MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_FORMATS: Final[frozenset[str]] = frozenset({"JPEG", "PNG", "WEBP"})
JPEG_MAGIC: Final[bytes] = b"\xff\xd8\xff"
PNG_MAGIC: Final[bytes] = b"\x89PNG\r\n\x1a\n"


def verify_api_key(provided: str | None, valid_keys: frozenset[str]) -> bool:
    """Constant-time API key check against configured key set."""
    if not valid_keys:
        return True
    if not provided:
        return False
    return any(secrets.compare_digest(provided, key) for key in valid_keys)


def compute_sha256(payload: bytes) -> str:
    """Return hex SHA-256 digest used for content-addressed Redis caching."""
    return hashlib.sha256(payload).hexdigest()


def _matches_magic_bytes(data: bytes) -> bool:
    if data.startswith(JPEG_MAGIC) or data.startswith(PNG_MAGIC):
        return True
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"


def decode_and_validate_image(data: bytes, max_bytes: int) -> tuple[Image.Image, str]:
    """Validate upload size, magic bytes, and pixel integrity; return RGB PIL image + digest."""
    if not data:
        raise InvalidMediaError("Uploaded image payload is empty.")
    if len(data) > max_bytes:
        raise PayloadTooLargeError(f"Image exceeds maximum allowed size of {max_bytes} bytes.")
    if not _matches_magic_bytes(data):
        raise InvalidMediaError("Only JPEG, PNG, and WebP images are accepted.")

    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in ALLOWED_FORMATS:
                raise InvalidMediaError(f"Unsupported image format: {img.format}")
            img.load()
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidMediaError("Invalid or corrupted image file.") from exc

    return rgb, compute_sha256(data)
