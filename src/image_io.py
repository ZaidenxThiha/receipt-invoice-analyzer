"""Image loading and resizing shared by the phone app, the scanner and the model API."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import IO

from PIL import Image, ImageOps

PATCH_FACTOR = 28  # Qwen2.5-VL: 14 px patches merged 2x2
# Pixel budget for images sent to remote APIs. 1280 visual tokens matches the
# default max_pixels of hosted Qwen2.5-VL, so the server does not resize again.
API_MAX_PIXELS = 1280 * PATCH_FACTOR * PATCH_FACTOR  # 1,003,520 px


def open_oriented_image(source: bytes | str | Path | IO[bytes]) -> Image.Image:
    """Open an image as RGB, rotated upright according to its EXIF camera orientation."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    with Image.open(source) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def fit_to_pixel_budget(
    width: int,
    height: int,
    max_pixels: int = API_MAX_PIXELS,
    factor: int = PATCH_FACTOR,
) -> tuple[int, int]:
    """Return (width, height) within ``max_pixels``, each a multiple of ``factor``.

    Unlike capping the longest side, a pixel budget keeps tall receipts legible:
    a 1:4 receipt gets about 500x2000 px instead of 320x1280. Images under the
    budget are not scaled, only rounded down to the patch grid (at least one patch).
    """
    width, height = max(1, width), max(1, height)
    if width * height <= max_pixels:
        return max(factor, width // factor * factor), max(factor, height // factor * factor)

    scale = math.sqrt(max_pixels / float(width * height))
    target_w, target_h = width * scale, height * scale
    aspect = width / float(height)

    def grid(v: float) -> tuple[int, int]:
        low = max(factor, int(v // factor) * factor)
        return low, low + factor

    # Of the four nearest grid sizes inside the budget (rounding both down always
    # fits), keep the one closest to the original aspect ratio.
    candidates = [
        (w, h)
        for w in grid(target_w)
        for h in grid(target_h)
        if w * h <= max_pixels
    ]
    return min(candidates, key=lambda wh: (abs(wh[0] / wh[1] - aspect), -wh[0] * wh[1]))


def resize_to_pixel_budget(
    image: Image.Image,
    max_pixels: int = API_MAX_PIXELS,
    factor: int = PATCH_FACTOR,
) -> Image.Image:
    """Resize ``image`` (RGB) with :func:`fit_to_pixel_budget`; returns the same object if unchanged."""
    target = fit_to_pixel_budget(image.width, image.height, max_pixels, factor)
    if target == image.size:
        return image
    return image.resize(target, Image.LANCZOS)
