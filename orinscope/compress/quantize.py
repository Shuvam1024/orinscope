"""Post-training quantization with the calibration kept on the record.

Two INT8 files can be byte-for-byte the same size and differ only in which
activations the calibrator saw. This module quantizes weights (per tensor or
per channel, symmetric or asymmetric, with a min-max, percentile, or MSE clip),
quantizes activations from a chosen calibration subset, and reports error,
clipping, bytes and effective bits so the difference is visible.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from orinscope.compress.weights import CALIBRATION_POLICIES, ActivationSet, WeightSet

SCALE_BYTES = 4
ZERO_POINT_BYTES = 4


@dataclass(frozen=True)
class QuantConfig:
    precision: str = "int8"  # fp32 | fp16 | int8
    granularity: str = "per_channel"  # per_tensor | per_channel
    symmetric: bool = True
    clip: str = "minmax"  # minmax | percentile | mse
    calibration: str = "all"
    bits: int = 8

    @property
    def label(self) -> str:
        if self.precision != "int8":
            return self.precision
        return f"int{self.bits} {self.granularity} {'sym' if self.symmetric else 'asym'} {self.clip} cal={self.calibration}"


def qrange(bits: int, symmetric: bool) -> tuple[int, int]:
    if symmetric:
        return -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1
    return 0, 2**bits - 1


def clip_range(x: np.ndarray, method: str, symmetric: bool, bits: int, percentile: float = 99.9) -> tuple[float, float]:
    """Choose the real-valued range [lo, hi] that maps onto the integer grid."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if method == "minmax":
        lo, hi = float(x.min()), float(x.max())
    elif method == "percentile":
        lo, hi = float(np.percentile(x, 100 - percentile)), float(np.percentile(x, percentile))
    elif method == "mse":
        amax = float(np.abs(x).max()) or 1.0
        best, best_err = amax, np.inf
        for frac in np.linspace(0.3, 1.0, 36):
            a = amax * frac
            lo_c, hi_c = (-a, a) if symmetric else (max(float(x.min()), -a), min(float(x.max()), a))
            err = float(np.mean((fake_quant(x, lo_c, hi_c, bits, symmetric) - x) ** 2))
            if err < best_err:
                best, best_err = a, err
        lo, hi = (-best, best) if symmetric else (max(float(x.min()), -best), min(float(x.max()), best))
    else:
        raise ValueError(f"unknown clip method {method!r}")
    if symmetric:
        a = max(abs(lo), abs(hi))
        return -a, a
    return min(lo, 0.0), max(hi, 0.0)


def scale_zero(lo: float, hi: float, bits: int, symmetric: bool) -> tuple[float, int]:
    qmin, qmax = qrange(bits, symmetric)
    if symmetric:
        scale = max(abs(lo), abs(hi)) / qmax if hi > 0 or lo < 0 else 1.0
        return (scale or 1.0), 0
    scale = (hi - lo) / (qmax - qmin) or 1.0
    return scale, int(np.clip(round(qmin - lo / scale), qmin, qmax))


def fake_quant(x: np.ndarray, lo: float, hi: float, bits: int, symmetric: bool) -> np.ndarray:
    """Quantize then dequantize, so the error can be measured in real units."""
    scale, zero = scale_zero(lo, hi, bits, symmetric)
    qmin, qmax = qrange(bits, symmetric)
    q = np.clip(np.round(x / scale) + zero, qmin, qmax)
    return (q - zero) * scale


def quantize_weight(w: np.ndarray, cfg: QuantConfig) -> tuple[np.ndarray, int]:
    """Return (dequantized weights, number of scale/zero pairs stored)."""
    if cfg.precision == "fp32":
        return w.copy(), 0
    if cfg.precision == "fp16":
        return w.astype(np.float16).astype(np.float32), 0
    if cfg.granularity == "per_tensor":
        lo, hi = clip_range(w, cfg.clip, cfg.symmetric, cfg.bits)
        return fake_quant(w, lo, hi, cfg.bits, cfg.symmetric).astype(np.float32), 1
    out = np.empty_like(w)
    for c in range(w.shape[0]):
        lo, hi = clip_range(w[c], cfg.clip, cfg.symmetric, cfg.bits)
        out[c] = fake_quant(w[c], lo, hi, cfg.bits, cfg.symmetric)
    return out, w.shape[0]


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a))
    return float(np.linalg.norm(a - b)) / denom if denom else 0.0


def evaluate(ws: WeightSet, acts: ActivationSet, cfg: QuantConfig) -> dict[str, Any]:
    deq_tensors, pairs, w_err = [], 0, []
    for w in ws.tensors.values():
        dq, n = quantize_weight(w, cfg)
        deq_tensors.append(dq)
        pairs += n
        w_err.append(relative_error(w, dq))
    if cfg.precision == "int8":
        calib = acts.subset(cfg.calibration)
        lo, hi = clip_range(calib, cfg.clip, cfg.symmetric, cfg.bits)
        a_dq = fake_quant(acts.values, lo, hi, cfg.bits, cfg.symmetric)
        clipped = float(np.mean((acts.values < lo) | (acts.values > hi)))
        a_err = relative_error(acts.values, a_dq)
        elem_bytes = cfg.bits / 8.0
        meta = pairs * (SCALE_BYTES + (0 if cfg.symmetric else ZERO_POINT_BYTES))
    else:
        clipped, a_err = (
            0.0,
            (relative_error(acts.values, acts.values.astype(np.float16).astype(np.float32)) if cfg.precision == "fp16" else 0.0),
        )
        elem_bytes = 2.0 if cfg.precision == "fp16" else 4.0
        meta = 0
    total = ws.params * elem_bytes + meta
    return {
        "config": cfg.label,
        "precision": cfg.precision,
        "calibration": cfg.calibration if cfg.precision == "int8" else None,
        "weight_rel_error": float(np.mean(w_err)),
        "activation_rel_error": a_err,
        "activations_clipped": clipped,
        "bytes": total,
        "bits_per_weight": total * 8.0 / ws.params,
    }


def default_configs() -> Iterable[QuantConfig]:
    yield QuantConfig("fp32")
    yield QuantConfig("fp16")
    for gran, sym, clip in product(("per_tensor", "per_channel"), (True, False), ("minmax", "percentile", "mse")):
        yield QuantConfig("int8", gran, sym, clip, "all")
    for cal in CALIBRATION_POLICIES[1:]:
        yield QuantConfig("int8", "per_channel", True, "minmax", cal)


def pareto_front(
    rows: Sequence[dict[str, Any]], keys: Sequence[str] = ("bits_per_weight", "weight_rel_error", "activation_rel_error")
) -> list[dict[str, Any]]:
    """Rows that no other row beats on every objective (lower is better on all of them)."""

    def dominates(o: dict[str, Any], r: dict[str, Any]) -> bool:
        return all(o[k] <= r[k] for k in keys) and any(o[k] < r[k] for k in keys)

    front = [r for r in rows if not any(dominates(o, r) for o in rows if o is not r)]
    return sorted(front, key=lambda r: r[keys[0]])


def sweep(ws: WeightSet, acts: ActivationSet, configs: Iterable[QuantConfig] | None = None) -> dict[str, Any]:
    rows = [evaluate(ws, acts, c) for c in (configs or default_configs())]
    return {"model": ws.name, "source": ws.source, "params": ws.params, "rows": rows, "pareto": [r["config"] for r in pareto_front(rows)]}
