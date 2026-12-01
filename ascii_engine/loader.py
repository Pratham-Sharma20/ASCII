"""Decode an uploaded file into an untouched RGBA array."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 40 * 1024 * 1024
MAX_PIXELS = 100_000_000

# Pillow warns at ~89 MP and raises at 2x that; use our own hard ceiling instead.
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class ImageLoadError(Exception):
    """Raised with a message that is safe to show to the user."""


def load_rgba(data: bytes) -> np.ndarray:
    """Return the image as a (H, W, 4) uint8 array.

    The pixel values are exactly what the file decodes to: no resizing, no ICC
    conversion, no colour correction. The only geometric step is applying the
    EXIF orientation tag, so a phone photo is oriented the way a viewer shows it.
    """
    if not data:
        raise ImageLoadError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise ImageLoadError(f"The file is larger than {MAX_BYTES // 2**20} MB.")

    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()  # force a full decode so truncated files fail here
            im = ImageOps.exif_transpose(im)
            rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    except UnidentifiedImageError:
        raise ImageLoadError("This file isn't a supported image format.") from None
    except Image.DecompressionBombError:
        raise ImageLoadError(f"The image has more than {MAX_PIXELS:,} pixels.") from None
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise ImageLoadError(f"The image is corrupted or truncated ({exc}).") from None

    h, w = rgba.shape[:2]
    if h < 2 or w < 2:
        raise ImageLoadError("The image is too small to convert.")
    return rgba
