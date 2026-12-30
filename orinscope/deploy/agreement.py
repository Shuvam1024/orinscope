"""Backend agreement: latency, speedup, output drift, and decision parity.

Swapping a framework model for an optimized engine (TensorRT, ONNX Runtime,
FP16) is only a win if it is meaningfully faster and its outputs still agree.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from orinscope.core.stats import finite_values, mean, percentile

REL_FLOOR = 1e-3


def latency(samples_ms: Sequence[float]) -> dict[str, float]:
    xs = finite_values(samples_ms, "latency")
    if not xs:
        raise ValueError("no latency samples")
    if min(xs) < 0:
        raise ValueError("negative duration")
    p50, p95 = percentile(xs, 50), percentile(xs, 95)
    return {"n": len(xs), "mean": mean(xs), "p50": p50, "p95": p95, "p99": percentile(xs, 99), "worst": max(xs), "jitter": p95 - p50}


def speedup(base_ms: float, other_ms: float) -> dict[str, Any]:
    if base_ms <= 0 or other_ms <= 0:
        raise ValueError("latencies must be positive")
    return {"factor": base_ms / other_ms, "saved_ms": base_ms - other_ms, "faster": other_ms < base_ms}


def _arrays(a: Sequence[float], b: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(finite_values(np.ravel(a), "a"))
    y = np.asarray(finite_values(np.ravel(b), "b"))
    if x.shape != y.shape or x.size == 0:
        raise ValueError(f"outputs differ in size ({x.size} vs {y.size}) or are empty")
    return x, y


def deviation(a: Sequence[float], b: Sequence[float], floor: float = REL_FLOOR) -> dict[str, Any]:
    """Largest absolute and relative deviation, with where each happens.

    Relative error divides by max(|a|, floor) so near-zero logits cannot make it explode.
    """
    x, y = _arrays(a, b)
    absdev = np.abs(x - y)
    reldev = absdev / np.maximum(np.abs(x), floor)
    ia, ir = int(np.argmax(absdev)), int(np.argmax(reldev))
    return {
        "n": int(x.size),
        "max_abs": float(absdev[ia]),
        "max_abs_index": ia,
        "max_rel": float(reldev[ir]),
        "max_rel_index": ir,
        "rel_floor": floor,
    }


def top1(rows_a: Sequence[Sequence[float]], rows_b: Sequence[Sequence[float]]) -> dict[str, Any]:
    a, b = np.asarray(rows_a, dtype=float), np.asarray(rows_b, dtype=float)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("score batches must be the same 2-D shape")
    pa, pb = a.argmax(axis=1), b.argmax(axis=1)
    flips = [int(i) for i in np.nonzero(pa != pb)[0]]
    return {"rows": int(a.shape[0]), "agree": int(a.shape[0] - len(flips)), "rate": 1 - len(flips) / a.shape[0], "flipped_rows": flips}


def margin_certificate(rows: Sequence[Sequence[float]], max_abs_dev: float) -> dict[str, Any]:
    """Can any prediction flip, given each score may move by up to `max_abs_dev`?

    The top score can fall by d and the runner-up rise by d, so the gap can
    close by 2d. A row is safe when its top-two gap exceeds 2d.
    """
    s = np.sort(np.asarray(rows, dtype=float), axis=1)
    if s.shape[1] < 2:
        raise ValueError("need at least two classes")
    gaps = s[:, -1] - s[:, -2]
    at_risk = [int(i) for i in np.nonzero(gaps <= 2 * max_abs_dev)[0]]
    return {"smallest_gap": float(gaps.min()), "bound": 2 * max_abs_dev, "certified": not at_risk, "rows_at_risk": at_risk}


def compare(doc: dict[str, Any]) -> dict[str, Any]:
    """Run every check on a JSON document of timings and outputs for two backends."""
    base, opt = latency(doc["timings_base"]), latency(doc["timings_optimized"])
    out: dict[str, Any] = {"latency_base": base, "latency_optimized": opt, "speedup_p50": speedup(base["p50"], opt["p50"])}
    if "flat_logits_base" in doc:
        out["deviation"] = deviation(doc["flat_logits_base"], doc["flat_logits_opt"])
    if "batched_scores_base" in doc:
        dev = deviation(doc["batched_scores_base"], doc["batched_scores_opt"])
        out["batch_deviation"] = dev
        out["top1"] = top1(doc["batched_scores_base"], doc["batched_scores_opt"])
        out["certificate"] = margin_certificate(doc["batched_scores_base"], dev["max_abs"])
    return out
