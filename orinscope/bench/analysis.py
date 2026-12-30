"""Reading a run of timings: warm-up, summary, split populations, and drift.

A mean over a run that includes CUDA context creation, cuDNN autotuning, or a
clock ramp is not a latency. These checks decide which samples describe the
steady state and whether that steady state is one population at all.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from orinscope.core.provenance import Reading, computed
from orinscope.core.stats import finite_values, median, summarize


def warmup_length(samples: Sequence[float], tolerance: float = 0.5) -> Reading:
    """Count the leading samples that sit well above the settled level.

    The settled level is the median of the second half of the run. A sample is
    warm-up while it exceeds `(1 + tolerance)` times that level; the first
    sample under the line ends warm-up.
    """
    xs = finite_values(samples, "samples")
    if len(xs) < 4:
        raise ValueError("need at least 4 samples to separate warm-up from steady state")
    settled = median(xs[len(xs) // 2 :])
    line = (1.0 + tolerance) * settled
    n = 0
    while n < len(xs) and xs[n] > line:
        n += 1
    return computed(
        n,
        f"leading samples above (1 + {tolerance}) x median of the second half",
        settled_ms=settled,
        threshold_ms=line,
        kept=len(xs) - n,
    )


def split_population(samples: Sequence[float], gap_ratio: float = 20.0, min_share: float = 0.10, trim: float = 0.05) -> Reading:
    """Detect a run that is really two runs (for example two clock states).

    Sort the trimmed samples and find the widest gap between neighbours. It is
    a split when that gap is at least `gap_ratio` times the median gap and each
    side holds at least `min_share` of the samples.
    """
    xs = sorted(finite_values(samples, "samples"))
    if len(xs) < 20:
        return computed(False, "too few samples to judge (need 20)", gap_ratio=None)
    k = int(len(xs) * trim)
    core = xs[k : len(xs) - k] if k else xs
    gaps = [b - a for a, b in zip(core, core[1:])]
    widest = max(range(len(gaps)), key=gaps.__getitem__)
    typical = median(gaps)
    if typical <= 0:  # timer resolution makes many gaps exactly zero; use the other positive gaps instead
        positive = [g for i, g in enumerate(gaps) if g > 0 and i != widest]
        typical = sum(positive) / len(positive) if positive else 0.0
    ratio = gaps[widest] / typical if typical > 0 else (float("inf") if gaps[widest] > 0 else 0.0)
    left, right = widest + 1 + k, len(xs) - (widest + 1 + k)
    share_ok = min(left, right) >= min_share * len(xs)
    split = ratio >= gap_ratio and share_ok
    return computed(
        split,
        f"widest gap >= {gap_ratio}x median gap with >= {min_share:.0%} of samples per side",
        gap_ratio=round(ratio, 2),
        widest_gap_ms=gaps[widest],
        between_ms=[core[widest], core[widest + 1]],
        sides=[left, right],
    )


def drift(samples: Sequence[float], tolerance: float = 0.10) -> Reading:
    """Compare the median of the first third with the last third of the run."""
    xs = finite_values(samples, "samples")
    if len(xs) < 12:
        return computed(None, "too few samples to judge drift (need 12)")
    third = len(xs) // 3
    first, last = median(xs[:third]), median(xs[-third:])
    change = (last - first) / first if first else 0.0
    return computed(
        abs(change) > tolerance,
        f"|median(last third) / median(first third) - 1| > {tolerance:.0%}",
        first_third_ms=first,
        last_third_ms=last,
        relative_change=change,
    )


def analyze_run(samples: Sequence[float], tolerance: float = 0.5) -> dict[str, Any]:
    warm = warmup_length(samples, tolerance)
    steady = list(samples)[warm.value :]
    return {
        "warmup": warm,
        "all_samples": summarize(samples),
        "steady_state": summarize(steady),
        "split_population": split_population(steady),
        "drift": drift(steady),
    }
