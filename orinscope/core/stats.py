"""Small, dependency-free statistics used across the toolkit."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def finite_values(values: Iterable[float], what: str = "value") -> list[float]:
    """Return values as floats, refusing NaN, infinity, and booleans."""
    out: list[float] = []
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{what}[{i}] is {v!r}, not a number")
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"{what}[{i}] is {f}, which cannot be averaged in")
        out.append(f)
    return out


def percentile(values: Sequence[float], q: float) -> float:
    """Linearly interpolated percentile (the same rule as numpy's default)."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"percentile q={q} is outside [0, 100]")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def median(values: Sequence[float]) -> float:
    return percentile(values, 50.0)


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of an empty sequence")
    return math.fsum(values) / len(values)


def stdev(values: Sequence[float]) -> float:
    """Sample standard deviation (n - 1); zero for a single value."""
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(math.fsum((v - m) ** 2 for v in values) / (len(values) - 1))


def summarize(values: Iterable[float], quantiles: Sequence[float] = (50, 95, 99)) -> dict[str, float]:
    xs = finite_values(values)
    if not xs:
        raise ValueError("cannot summarize an empty sample")
    out = {
        "n": len(xs),
        "mean": mean(xs),
        "std": stdev(xs),
        "min": min(xs),
        "max": max(xs),
    }
    for q in quantiles:
        out[f"p{q:g}"] = percentile(xs, q)
    return out
