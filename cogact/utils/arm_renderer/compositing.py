"""Alpha compositing for the RGBA overlays the renderers produce.

pyrender blends against a transparent-black clear colour, so its output is premultiplied: RGB
is already scaled by coverage and the alpha channel is the antialiased coverage itself. Every
helper here assumes that convention.
"""
from __future__ import annotations

import cv2
import numpy as np


def composite_over(rgba: np.ndarray, background, *, bgr: bool = False) -> np.ndarray:
    """Blend a premultiplied RGBA overlay onto `background`; returns (H, W, 3) uint8.

    `background` is either an (H, W, 3) image or a single colour. The overlay's RGB has
    already been scaled by its own alpha, so the background contributes 1 - alpha and the
    foreground is added as-is. Set `bgr` when the background and the desired output are BGR.

    Uses OpenCV uint8 channel operations. Channels are split before compositing;
    passing a channel-strided view to OpenCV requires a contiguous copy.
    """
    assert rgba.ndim == 3 and rgba.shape[2] == 4, f"expected (H, W, 4) RGBA, got {rgba.shape}"
    assert rgba.dtype == np.uint8, f"expected uint8 RGBA, got {rgba.dtype}"
    H, W = rgba.shape[:2]
    r, g, b, a = cv2.split(rgba)
    fg = cv2.merge([b, g, r] if bgr else [r, g, b])
    bg = np.asarray(background)
    if bg.ndim == 1:
        bg = np.broadcast_to(bg, (H, W, 3))
    assert bg.shape == (H, W, 3), f"background must be (H, W, 3) or a colour, got {bg.shape}"
    bg = np.ascontiguousarray(bg, dtype=np.uint8)
    return cv2.add(fg, cv2.multiply(bg, cv2.merge([255 - a] * 3), scale=1.0 / 255))
