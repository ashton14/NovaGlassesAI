"""Image decoding and validation."""

from __future__ import annotations

import base64
import binascii
import io

from PIL import Image, ImageOps, UnidentifiedImageError

from app.errors import ImageTooLargeError, InvalidImageError, UnsupportedImageTypeError

ALLOWED_FORMATS = {"JPEG", "PNG", "MPO"}  # MPO = multi-picture JPEG some phone cameras produce


def decode_image(data: bytes, max_bytes: int) -> Image.Image:
    """Decode JPEG/PNG bytes into an upright RGB image. The format is sniffed, not trusted from headers."""
    if not data:
        raise InvalidImageError("Image is empty.")
    if len(data) > max_bytes:
        raise ImageTooLargeError(f"Image exceeds {max_bytes // (1024 * 1024)} MB limit.")
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        if fmt not in ALLOWED_FORMATS:
            raise UnsupportedImageTypeError(f"Unsupported image type {fmt or 'unknown'}; send JPEG or PNG.")
        img.load()
    except UnidentifiedImageError:
        raise UnsupportedImageTypeError("Could not identify image; send JPEG or PNG.") from None
    except (OSError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(f"Could not decode image: {exc}") from None
    img = ImageOps.exif_transpose(img)  # phone photos often rely on the EXIF orientation tag
    return img.convert("RGB")


def decode_base64_image(payload: str, max_bytes: int) -> Image.Image:
    if payload.startswith("data:"):
        _, _, payload = payload.partition(",")
    # base64 inflates by 4/3; reject before decoding absurd payloads
    if len(payload) > max_bytes * 4 // 3 + 4:
        raise ImageTooLargeError(f"Image exceeds {max_bytes // (1024 * 1024)} MB limit.")
    try:
        data = base64.b64decode("".join(payload.split()), validate=True)
    except (binascii.Error, ValueError):
        raise InvalidImageError("image_base64 is not valid base64.") from None
    return decode_image(data, max_bytes)
