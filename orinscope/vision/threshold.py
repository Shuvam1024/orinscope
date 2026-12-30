"""Otsu thresholding and binary cleanup."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def otsu_threshold(gray: np.ndarray) -> int:
    """Threshold (0-255) that maximizes between-class variance of the histogram."""
    hist = np.bincount(np.clip(gray, 0, 255).astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        raise ValueError("empty image")
    p = hist / total
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega))
    between[~np.isfinite(between)] = 0.0
    return int(np.argmax(between))


def binarize(gray: np.ndarray, threshold: int | None = None) -> tuple[np.ndarray, int]:
    t = otsu_threshold(gray) if threshold is None else threshold
    return np.asarray(gray) > t, t


def clean(mask: np.ndarray, open_size: int = 3, close_size: int = 3, min_area: int = 0) -> np.ndarray:
    """Opening removes specks, closing fills pinholes, and small components are dropped."""
    out = mask.astype(bool)
    if open_size > 1:
        out = ndimage.binary_opening(out, structure=np.ones((open_size, open_size)))
    if close_size > 1:
        out = ndimage.binary_closing(out, structure=np.ones((close_size, close_size)))
    if min_area > 0:
        labels, n = ndimage.label(out)
        if n:
            areas = ndimage.sum(out, labels, index=np.arange(1, n + 1))
            keep = np.concatenate([[False], areas >= min_area])
            out = keep[labels]
    return out
