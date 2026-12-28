"""Image letterboxing and tensor preparation using Pillow + NumPy (no OpenCV)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class LetterboxMeta:
    orig_w: int
    orig_h: int
    scale: float
    pad_x: float
    pad_y: float
    target_size: int


def preprocess_image(
    image: Image.Image,
    target_size: int,
    normalize: bool = True,
    center_pad: bool = True,
    pad_value: int = 114,
) -> tuple[np.ndarray, LetterboxMeta]:
    """Apply EXIF transpose, RGB conversion, aspect-preserving letterbox, and NCHW layout."""
    transposed = ImageOps.exif_transpose(image)
    rgb = transposed.convert("RGB")
    orig_w, orig_h = rgb.size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("Image must have positive dimensions.")

    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), color=(pad_value, pad_value, pad_value))

    if center_pad:
        pad_x = float((target_size - new_w) // 2)
        pad_y = float((target_size - new_h) // 2)
    else:
        pad_x = 0.0
        pad_y = 0.0

    canvas.paste(resized, (int(pad_x), int(pad_y)))

    arr = np.asarray(canvas, dtype=np.float32)
    if normalize:
        arr /= 255.0
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # (1, 3, H, W)
    tensor = np.ascontiguousarray(tensor, dtype=np.float32)

    meta = LetterboxMeta(
        orig_w=orig_w,
        orig_h=orig_h,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        target_size=target_size,
    )
    return tensor, meta


def unletterbox_to_normalized(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    meta: LetterboxMeta,
) -> dict[str, float]:
    """Map letterboxed pixel coordinates back to clamped normalized [0, 1] {x, y, width, height}."""
    ox1 = (x1 - meta.pad_x) / meta.scale
    oy1 = (y1 - meta.pad_y) / meta.scale
    ox2 = (x2 - meta.pad_x) / meta.scale
    oy2 = (y2 - meta.pad_y) / meta.scale

    ox1 = max(0.0, min(float(meta.orig_w), ox1))
    oy1 = max(0.0, min(float(meta.orig_h), oy1))
    ox2 = max(0.0, min(float(meta.orig_w), ox2))
    oy2 = max(0.0, min(float(meta.orig_h), oy2))

    w = max(0.0, ox2 - ox1)
    h = max(0.0, oy2 - oy1)

    return {
        "x": round(ox1 / meta.orig_w, 5),
        "y": round(oy1 / meta.orig_h, 5),
        "width": round(w / meta.orig_w, 5),
        "height": round(h / meta.orig_h, 5),
    }
