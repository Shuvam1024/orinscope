"""Two sensors on one board share a timeline only after the clocks are checked.

Audio hops and camera frames disagree by construction. This measures the grid
quantisation floor, validates capture-to-decision stamp triples, checks that
two processes read the same monotonic clock, then sizes a matching window
against trapezoidal coverage of residual skew.

    python3 clocks.py
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any, Sequence

MS_PER_S = 1000.0
UNIFORM_VARIANCE_DIVISOR = 12.0
COMFORTABLE_MARGIN = 2.0


class ClockError(ValueError):
    """A timing input this module refuses to do arithmetic on."""


class SkewError(ValueError):
    """A calibration input this module refuses to draw a conclusion from."""


def _c_finite(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ClockError(f"{what} is {v!r}, which is not a number.")
    f = float(v)
    if not math.isfinite(f):
        raise ClockError(f"{what} is {f}, which is not a finite number.")
    return f


def _c_positive(v: Any, what: str) -> float:
    f = _c_finite(v, what)
    if f <= 0.0:
        raise ClockError(
            f"{what} is {f}. A grid spacing, a duration or a rate of zero "
            "makes this arithmetic divide by nothing."
        )
    return f


def _c_nonneg(v: Any, what: str) -> float:
    f = _c_finite(v, what)
    if f < 0.0:
        raise ClockError(f"{what} is {f}.")
    return f


def _s_finite(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SkewError(f"{what} is {v!r}, which is not a number.")
    f = float(v)
    if not math.isfinite(f):
        raise SkewError(f"{what} is {f}, which is not a finite number.")
    return f


def _s_positive(v: Any, what: str) -> float:
    f = _s_finite(v, what)
    if f <= 0.0:
        raise SkewError(f"{what} is {f}.")
    return f


def _s_nonneg(v: Any, what: str) -> float:
    f = _s_finite(v, what)
    if f < 0.0:
        raise SkewError(f"{what} is {f}.")
    return f


def worst_case_skew_ms(hop_ms: float, frame_ms_: float) -> float:
    return _c_positive(hop_ms, "hop_ms") / 2.0 + _c_positive(frame_ms_, "frame_ms") / 2.0


def rms_skew_ms(hop_ms: float, frame_ms_: float) -> float:
    a = _c_positive(hop_ms, "hop_ms")
    b = _c_positive(frame_ms_, "frame_ms")
    return math.sqrt((a * a + b * b) / UNIFORM_VARIANCE_DIVISOR)


def quantisation_floor(hop_ms: float, frame_ms_: float) -> dict[str, Any]:
    a = _c_positive(hop_ms, "hop_ms")
    b = _c_positive(frame_ms_, "frame_ms")
    wc = worst_case_skew_ms(a, b)
    rms = rms_skew_ms(a, b)
    va, vb = a * a, b * b
    dominant = "hop" if a >= b else "frame"
    return {
        "worst_case_ms": wc,
        "rms_ms": rms,
        "ratio": wc / rms,
        "dominant": dominant,
        "dominant_share": max(va, vb) / (va + vb),
    }


def stamp_triple(capture_s: float, available_s: float, decided_s: float) -> dict[str, float]:
    c = _c_nonneg(capture_s, "capture_s")
    a = _c_nonneg(available_s, "available_s")
    d = _c_nonneg(decided_s, "decided_s")
    if a < c or d < a:
        raise ClockError(
            f"capture_s={c}, available_s={a}, decided_s={d}. An event cannot "
            "be processed before it arrives or arrive before it is captured."
        )
    return {
        "capture_s": c,
        "available_s": a,
        "decided_s": d,
        "to_available_ms": (a - c) * MS_PER_S,
        "to_decided_ms": (d - a) * MS_PER_S,
        "total_ms": (d - c) * MS_PER_S,
    }


def clock_agreement_ms(readings_a: Sequence[float], readings_b: Sequence[float]) -> float:
    a, b = list(readings_a), list(readings_b)
    if not a or not b:
        raise ClockError("clock readings are empty.")
    if len(a) != len(b):
        raise ClockError(f"{len(a)} readings against {len(b)}.")
    worst = 0.0
    for i, (x, y) in enumerate(zip(a, b)):
        xf, yf = _c_finite(x, f"readings_a[{i}]"), _c_finite(y, f"readings_b[{i}]")
        worst = max(worst, abs(xf - yf))
    return worst * MS_PER_S


def window_covers_residual(window_s: float, residual_ms_: float) -> dict[str, Any]:
    window_ms = _s_positive(window_s, "window_s") * MS_PER_S
    residual_ms = _s_nonneg(residual_ms_, "residual_ms")
    if residual_ms == 0.0:
        raise SkewError(
            "residual_ms is 0.0. A zero residual means both streams read the "
            "same clock or source."
        )
    margin = window_ms / residual_ms
    return {
        "window_ms": window_ms,
        "residual_ms": residual_ms,
        "margin": margin,
        "covers": window_ms > residual_ms,
        "comfortable": margin >= COMFORTABLE_MARGIN,
    }


def coverage(half_width_ms: float, hop_ms: float, frame_ms: float) -> float:
    w = _s_nonneg(half_width_ms, "half_width_ms")
    a0, b0 = _s_positive(hop_ms, "hop_ms"), _s_positive(frame_ms, "frame_ms")
    a, b = min(a0, b0), max(a0, b0)
    knee_lo, knee_hi = (b - a) / 2.0, (b + a) / 2.0
    if w <= knee_lo:
        return 2.0 * w / b
    if w >= knee_hi:
        return 1.0
    u = knee_hi - w
    return (b - a) / b + (a * a - u * u) / (a * b)


def coverage_knee(hop_ms: float, frame_ms: float) -> dict[str, float]:
    a0, b0 = _s_positive(hop_ms, "hop_ms"), _s_positive(frame_ms, "frame_ms")
    a, b = min(a0, b0), max(a0, b0)
    plateau_ends_ms = (b - a) / 2.0
    full_ms = (b + a) / 2.0
    return {
        "plateau_ends_ms": plateau_ends_ms,
        "full_ms": full_ms,
        "coverage_at_plateau": 2.0 * plateau_ends_ms / b,
    }


def _demo() -> dict:
    floor = quantisation_floor(100.0, 1000.0 / 30.0)
    triple = stamp_triple(0.0, 0.1, 0.712)
    agree = clock_agreement_ms([0.0, 9.995], [0.0, 9.995])
    knee = coverage_knee(100.0, 33.333)
    cov = coverage(100.0, 100.0, 33.333)
    window = window_covers_residual(0.25, 45.6)
    return {
        "quantisation_floor": floor,
        "stamp_triple": triple,
        "clock_agreement_ms": agree,
        "coverage_knee": knee,
        "coverage_at_100ms": cov,
        "window_check": window,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check clocks and size an A/V matching window.")
    parser.add_argument("-o", "--output", default="clocks_demo.json")
    args = parser.parse_args()
    doc = _demo()
    Path = __import__("pathlib").Path
    Path(args.output).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
