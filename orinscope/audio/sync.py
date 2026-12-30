"""Putting audio and video on one timeline.

Audio decisions land on a hop grid and camera decisions on a frame grid, so
the two disagree even when nothing is wrong. This module sizes that floor,
splits delays with capture/available/decided stamps, measures sample-clock
drift, estimates the skew between streams from paired events, and sizes the
matching window from the resulting coverage curve.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from orinscope.core.stats import median, percentile


def quantization_floor(hop_ms: float, frame_ms: float) -> dict[str, Any]:
    """Disagreement forced by the two grids alone.

    Each stream's decision time is off by a uniform error up to one grid step.
    The difference of the two errors is bounded by (hop + frame) / 2 around its
    centre, with RMS sqrt((hop^2 + frame^2) / 12).
    """
    if hop_ms <= 0 or frame_ms <= 0:
        raise ValueError("grid steps must be positive")
    total_var = (hop_ms**2 + frame_ms**2) / 12.0
    dominant = "hop" if hop_ms >= frame_ms else "frame"
    return {
        "worst_case_ms": (hop_ms + frame_ms) / 2.0,
        "rms_ms": math.sqrt(total_var),
        "dominant": dominant,
        "dominant_share_of_variance": max(hop_ms, frame_ms) ** 2 / (hop_ms**2 + frame_ms**2),
    }


def stamp_split(capture_s: float, available_s: float, decided_s: float) -> dict[str, float]:
    """Split latency into driver delay (capture -> available) and code delay (available -> decided)."""
    if not capture_s <= available_s <= decided_s:
        raise ValueError("stamps must satisfy capture <= available <= decided")
    return {
        "driver_ms": (available_s - capture_s) * 1e3,
        "code_ms": (decided_s - available_s) * 1e3,
        "total_ms": (decided_s - capture_s) * 1e3,
    }


def clock_agreement_ms(a: Sequence[float], b: Sequence[float]) -> float:
    """Worst disagreement between paired reads of what should be the same monotonic clock."""
    if len(a) != len(b) or not a:
        raise ValueError("need equal, non-empty sequences of paired readings")
    return max(abs(x - y) for x, y in zip(a, b)) * 1e3


def sample_clock_drift(
    frames: int, nominal_hz: float, elapsed_s: float, session_min: float | None = None, budget_s: float | None = None
) -> dict[str, Any]:
    """Compare the audio device's real sample rate with its nominal rate using the monotonic clock."""
    if frames <= 0 or nominal_hz <= 0 or elapsed_s <= 0:
        raise ValueError("frames, nominal rate and elapsed time must be positive")
    actual = frames / elapsed_s
    ppm = (actual - nominal_hz) / nominal_hz * 1e6
    out: dict[str, Any] = {"actual_hz": actual, "ppm": ppm, "drift_s_per_hour": ppm * 1e-6 * 3600}
    if session_min is not None:
        out["drift_s_over_session"] = ppm * 1e-6 * session_min * 60
    if budget_s is not None and ppm:
        out["minutes_until_budget"] = budget_s / (abs(ppm) * 1e-6) / 60
    return out


def coarse_offset(audio_s: Sequence[float], vision_s: Sequence[float], tol_s: float = 0.2, max_offset_s: float = 2.0) -> float:
    """The audio-minus-vision offset that lines up the most events.

    When the skew is longer than the gap between events, nearest-neighbour
    pairing locks onto the wrong event. Instead, try every pairwise difference
    as a candidate offset and keep the one that matches the most events within
    `tol_s` (ties go to the smaller total residual).
    """
    best, best_key = 0.0, (-1, 0.0)
    for d in {round(a - v, 4) for a in audio_s for v in vision_s if abs(a - v) <= max_offset_s}:
        resid = [min(abs(a - d - v) for v in vision_s) for a in audio_s]
        hits = [r for r in resid if r <= tol_s]
        key = (len(hits), -sum(hits))
        if key > best_key:
            best, best_key = d, key
    return best


def estimate_skew(audio_s: Sequence[float], vision_s: Sequence[float], tol_s: float = 0.2, max_offset_s: float = 2.0) -> dict[str, Any]:
    """Estimate the audio-to-vision skew from events both streams saw.

    Finds a coarse offset that lines up the most events, pairs each audio event
    with the vision event nearest to it after that shift, and takes the median
    offset (robust to a stray pairing). The spread of the residuals around it
    is what the matching window must cover.
    """
    if not audio_s or not vision_s:
        raise ValueError("need events from both streams")
    coarse = coarse_offset(audio_s, vision_s, tol_s, max_offset_s)
    pairs = []
    for a in audio_s:
        v = min(vision_s, key=lambda v: abs((a - coarse) - v))
        if abs(a - v - coarse) <= tol_s:
            pairs.append((a, v))
    offsets = [a - v for a, v in pairs]
    skew = median(offsets)
    residual_ms = [(o - skew) * 1e3 for o in offsets]
    return {
        "pairs": len(pairs),
        "coarse_offset_s": coarse,
        "skew_s": skew,
        "residual_ms": {
            "p5": percentile(residual_ms, 5),
            "p50": percentile(residual_ms, 50),
            "p95": percentile(residual_ms, 95),
            "max_abs": max(abs(r) for r in residual_ms),
            "rms": math.sqrt(sum(r * r for r in residual_ms) / len(residual_ms)),
        },
        "abs_residual_ms_at": {f"p{q}": percentile([abs(r) for r in residual_ms], q) for q in (50, 90, 95)},
        "offsets_s": offsets,
    }


def coverage(half_width_ms: float, hop_ms: float, frame_ms: float) -> float:
    """Fraction of grid-quantization disagreement a window of +/- half_width_ms captures.

    The difference of two uniform errors (widths a <= b) has a trapezoidal
    density: flat out to (b - a) / 2, falling linearly to zero at (a + b) / 2.
    """
    if half_width_ms < 0:
        raise ValueError("half width must be non-negative")
    a, b = sorted((frame_ms, hop_ms))
    plateau, full = (b - a) / 2.0, (a + b) / 2.0
    if half_width_ms >= full:
        return 1.0
    if half_width_ms <= plateau:
        return 2.0 * half_width_ms / b
    return 1.0 - (full - half_width_ms) ** 2 / (a * b)


def window_for(target: float, hop_ms: float, frame_ms: float, residual_ms: float = 0.0) -> dict[str, Any]:
    """Smallest half-width that reaches `target` coverage of the grid floor, plus measured residual skew."""
    if not 0 < target <= 1:
        raise ValueError("target coverage must be in (0, 1]")
    a, b = sorted((frame_ms, hop_ms))
    plateau, full = (b - a) / 2.0, (a + b) / 2.0
    if target <= 2 * plateau / b:
        h = target * b / 2.0
    else:
        h = full - math.sqrt((1.0 - target) * a * b)
    return {
        "target": target,
        "grid_half_width_ms": h,
        "residual_ms": residual_ms,
        "half_width_ms": h + residual_ms,
        "knees_ms": {"plateau_ends": plateau, "full": full},
    }
