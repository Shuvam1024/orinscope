"""Canny edge detection in NumPy and SciPy, without OpenCV.

Every stage is vectorized: Gaussian smoothing, Sobel gradients, non-maximum
suppression along the quantized gradient direction, a double threshold, and
hysteresis done as connected components (a weak edge survives only if its
8-connected component contains a strong edge). There are no per-pixel Python
loops, which is what made a first, loop-based version slow on the Jetson CPU.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def gradients(gray: np.ndarray, sigma: float = 1.4) -> tuple[np.ndarray, np.ndarray]:
    smooth = ndimage.gaussian_filter(gray.astype(np.float32), sigma)
    gx = ndimage.sobel(smooth, axis=1)
    gy = ndimage.sobel(smooth, axis=0)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def thin(mag: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Keep pixels that are the maximum along their gradient direction."""
    deg = (np.rad2deg(angle) + 180.0) % 180.0
    sector = np.zeros(mag.shape, dtype=np.int8)  # 0: horizontal gradient, 1: 45, 2: vertical, 3: 135
    sector[(deg >= 22.5) & (deg < 67.5)] = 1
    sector[(deg >= 67.5) & (deg < 112.5)] = 2
    sector[(deg >= 112.5) & (deg < 157.5)] = 3
    p = np.pad(mag, 1)
    c = p[1:-1, 1:-1]
    neighbours = {
        0: (p[1:-1, :-2], p[1:-1, 2:]),
        1: (p[2:, 2:], p[:-2, :-2]),
        2: (p[:-2, 1:-1], p[2:, 1:-1]),
        3: (p[:-2, 2:], p[2:, :-2]),
    }
    keep = np.zeros(mag.shape, dtype=bool)
    for s, (a, b) in neighbours.items():
        sel = sector == s
        keep |= sel & (c >= a) & (c >= b)
    return np.where(keep, mag, 0.0)


def hysteresis(thinned: np.ndarray, low: float, high: float) -> np.ndarray:
    weak_or_strong = thinned >= low
    labels, n = ndimage.label(weak_or_strong, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros(thinned.shape, dtype=bool)
    has_strong = np.zeros(n + 1, dtype=bool)
    has_strong[np.unique(labels[thinned >= high])] = True
    has_strong[0] = False
    return has_strong[labels]


def canny(gray: np.ndarray, low: float = 20.0, high: float = 60.0, sigma: float = 1.4) -> np.ndarray:
    """Boolean edge map. Thresholds are in gradient-magnitude units of a 0-255 image."""
    if low > high:
        raise ValueError("low threshold must not exceed high threshold")
    mag, ang = gradients(gray, sigma)
    return hysteresis(thin(mag, ang), low, high)
