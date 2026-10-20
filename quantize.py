"""Post-training quantization of weights and activations, and what it costs.

FP16 and INT8, per-tensor or per-channel scales, symmetric or asymmetric, and
three ways to pick the clip range. Each configuration is scored on weight and
activation error, stored bytes including the scales, and effective bits per
weight, and a Pareto front picks the ones nothing else beats.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from tensors import (
    SCALE_BYTES,
    ZERO_BYTES,
    Sample,
    Tensor,
    TensorError,
    dtype_bytes,
    elements,
    total_parameters,
)

PRECISIONS = ("fp32", "fp16", "int8")

# Where a scale lives. Group quantization would be the next step and needs a
# group size and a second level of scales; it is not implemented.
GRANULARITIES = ("per_tensor", "per_channel")

CLIP_METHODS = ("minmax", "percentile", "mse")

# Which activation samples a calibration policy shows the calibrator.
# `one_class` is deliberately wrong: it sees only the narrowest class.
CALIBRATIONS = ("all", "two_class", "first_8", "one_class")

DEFAULT_BITS = 8
DEFAULT_PERCENTILE = 99.9

# Clip candidates for the MSE search, evenly spaced from 1/32 of the observed
# range up to all of it. A grid stands in for solving for the optimum directly,
# and the count is named so a report can say which grid it used.
MSE_CANDIDATES = 32


def _round_half_up(x: float) -> int:
    """`x` to the nearest integer, halves going up, negatives included.

    Python's `round` is banker's rounding: `round(0.5)` is 0 and `round(2.5)`
    is 2. `int(x + 0.5)` truncates towards zero and is wrong for negatives,
    which is where the zero point lives.
    """
    return int(math.floor(float(x) + 0.5))


def _qmin_qmax(bits: int, symmetric: bool) -> tuple[int, int]:
    """The signed integer range `bits` bits can hold under this convention.

    Asymmetric keeps every code: -128..127 for eight bits. Symmetric gives up
    the most negative one so the range is centred on zero: -127..127.
    """
    b = int(bits)
    if b < 2:
        raise TensorError(f"{b} bits cannot carry a range")
    if symmetric:
        return -(2 ** (b - 1)) + 1, 2 ** (b - 1) - 1
    return -(2 ** (b - 1)), 2 ** (b - 1) - 1


def _scale_zero(rmin: float, rmax: float, bits: int,
                symmetric: bool) -> tuple[float, int]:
    qmin, qmax = _qmin_qmax(bits, symmetric)
    lo, hi = float(min(rmin, rmax)), float(max(rmin, rmax))
    if symmetric:
        m = max(abs(lo), abs(hi))
        lo, hi = -m, m
    else:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi == lo:
        return 1.0, 0
    s = (hi - lo) / (qmax - qmin)
    if symmetric:
        return s, 0
    z = _round_half_up(qmin - lo / s)
    return s, max(qmin, min(qmax, z))


def _channel_slice(t: Tensor, c: int) -> tuple[int, int]:
    if not 0 <= c < t.channels:
        raise TensorError(f"{t.name}: no channel {c} in {t.channels}")
    stride = t.channel_stride
    return c * stride, (c + 1) * stride


def _range_of(values: Sequence[float], method: str = "minmax",
              percentile: float = DEFAULT_PERCENTILE,
              bits: int = DEFAULT_BITS) -> tuple[float, float]:
    vals = [float(v) for v in values]
    if not vals:
        raise TensorError("no values to take a range over")
    if method not in CLIP_METHODS:
        raise TensorError(f"unknown clip method {method!r}; known: {list(CLIP_METHODS)}")
    if method == "minmax":
        return min(vals), max(vals)
    if method == "percentile":
        if not 0.0 < float(percentile) <= 100.0:
            raise TensorError(f"percentile {percentile} is not in (0, 100]")
        order = sorted(vals)
        n = len(order)
        lo_i = min(n - 1, int(math.floor((100.0 - float(percentile)) / 200.0 * n)))
        hi_i = max(0, n - 1 - lo_i)
        return order[min(lo_i, hi_i)], order[max(lo_i, hi_i)]
    lo0, hi0 = min(vals), max(vals)
    qmin, qmax = _qmin_qmax(bits, False)
    levels = float(qmax - qmin)
    best: tuple[float, float, float] | None = None
    for k in range(1, MSE_CANDIDATES + 1):
        f = float(k) / MSE_CANDIDATES
        lo, hi = lo0 * f, hi0 * f
        if hi <= lo:
            continue
        step = (hi - lo) / levels
        err = sum((v - min(hi, max(lo, v))) ** 2 for v in vals)
        err += len(vals) * step * step / 12.0
        if best is None or err < best[0]:
            best = (err, lo, hi)
    if best is None:
        raise TensorError("the MSE search found no usable clip")
    return best[1], best[2]


@dataclass(frozen=True)
class Quantized:
    """Integer codes with the scales and zero points that decode them."""

    name: str
    shape: tuple[int, ...]
    codes: tuple[int, ...]
    scales: tuple[float, ...]
    zeros: tuple[int, ...]
    bits: int
    granularity: str
    symmetric: bool
    clipped: int = 0

    @property
    def parameters(self) -> int:
        return elements(self.shape)

    @property
    def channels(self) -> int:
        return self.shape[0]

    @property
    def channel_stride(self) -> int:
        return elements(self.shape[1:]) if len(self.shape) > 1 else 1

    @property
    def scale_count(self) -> int:
        """How many (scale, zero) pairs this tensor carries on disk."""
        return len(self.scales)

    @property
    def clipped_fraction(self) -> float:
        return round(self.clipped / len(self.codes), 8) if self.codes else 0.0


def to_fp16(t: Tensor) -> Tensor:
    out = []
    for v in t.data:
        if not -65504.0 <= v <= 65504.0:
            raise TensorError(
                f"{t.name}: {v} is outside binary16's range; FP16 would store "
                "infinity"
            )
        out.append(round(struct.unpack("e", struct.pack("e", float(v)))[0], 8))
    return Tensor(name=t.name, shape=t.shape, data=tuple(out), dtype="fp16")


def as_tensor(name: str, values: Sequence[float]) -> Tensor:
    vals = tuple(float(v) for v in values)
    if not vals:
        raise TensorError(f"{name}: no values")
    return Tensor(name=name, shape=(len(vals),), data=vals, dtype="fp32")


def select_calibration(activations: Sequence[Sample],
                       policy: str = "all") -> tuple[float, ...]:
    acts = tuple(activations)
    if policy == "all":
        chosen = acts
    elif policy == "two_class":
        chosen = tuple(s for s in acts if s.cls in (0, 1))
    elif policy == "first_8":
        chosen = acts[:8]
    elif policy == "one_class":
        chosen = tuple(s for s in acts if s.cls == 0)
    else:
        raise TensorError(
            f"unknown calibration policy {policy!r}; known: {list(CALIBRATIONS)}"
        )
    if not chosen:
        raise TensorError(f"calibration policy {policy!r} selected no samples")
    return tuple(v for s in chosen for v in s.data)


def quantize_tensor(t: Tensor, bits: int = DEFAULT_BITS,
                    granularity: str = "per_tensor", symmetric: bool = True,
                    clip: str = "minmax",
                    percentile: float = DEFAULT_PERCENTILE,
                    given_range: tuple[float, float] | None = None) -> Quantized:
    if granularity not in GRANULARITIES:
        raise TensorError(
            f"unknown granularity {granularity!r}; known: {list(GRANULARITIES)}"
        )
    if clip not in CLIP_METHODS:
        raise TensorError(f"unknown clip method {clip!r}; known: {list(CLIP_METHODS)}")
    qmin, qmax = _qmin_qmax(bits, symmetric)
    if granularity == "per_channel":
        groups = [_channel_slice(t, c) for c in range(t.channels)]
    else:
        groups = [(0, len(t.data))]

    codes = [0] * len(t.data)
    scales: list[float] = []
    zeros: list[int] = []
    clipped = 0
    for lo, hi in groups:
        if given_range is not None:
            rlo, rhi = float(given_range[0]), float(given_range[1])
        else:
            rlo, rhi = _range_of(t.data[lo:hi], clip, percentile, bits)
        s, z = _scale_zero(rlo, rhi, bits, symmetric)
        scales.append(s)
        zeros.append(z)
        for i in range(lo, hi):
            q = _round_half_up(t.data[i] / s) + z
            if q < qmin or q > qmax:
                clipped += 1
            codes[i] = max(qmin, min(qmax, q))

    return Quantized(
        name=t.name, shape=tuple(t.shape), codes=tuple(codes),
        scales=tuple(scales), zeros=tuple(zeros), bits=int(bits),
        granularity=granularity, symmetric=bool(symmetric), clipped=clipped,
    )


def dequantize(qt: Quantized) -> Tensor:
    stride = qt.channel_stride if qt.granularity == "per_channel" else len(qt.codes)
    if stride <= 0:
        raise TensorError(f"{qt.name}: no codes to dequantize")
    out = []
    for i, q in enumerate(qt.codes):
        g = i // stride
        if g >= len(qt.scales):
            raise TensorError(
                f"{qt.name}: code {i} falls in group {g}, only {len(qt.scales)} scales"
            )
        out.append(round(qt.scales[g] * (int(q) - qt.zeros[g]), 8))
    return Tensor(name=qt.name, shape=qt.shape, data=tuple(out), dtype="fp32")



def quantization_error(before: Sequence[Tensor],
                       after: Sequence[Tensor]) -> dict[str, float]:
    b = list(before)
    a = list(after)
    if len(b) != len(a):
        raise TensorError(f"{len(b)} tensors before, {len(a)} after")
    num = 0.0
    den = 0.0
    worst = 0.0
    for x, y in zip(b, a):
        if len(x.data) != len(y.data):
            raise TensorError(
                f"{x.name}: {len(x.data)} values before, {len(y.data)} after"
            )
        for u, v in zip(x.data, y.data):
            d = u - v
            num += d * d
            den += u * u
            worst = max(worst, abs(d))
    frob = math.sqrt(num)
    return {
        "frobenius": round(frob, 8),
        "relative": round(frob / math.sqrt(den), 8) if den > 0.0 else 0.0,
        "max_abs": round(worst, 8),
    }



def bytes_stored(tensors: Sequence[Tensor], precision: str = "fp32",
                 granularity: str = "per_tensor") -> int:
    if precision not in PRECISIONS:
        raise TensorError(f"unknown precision {precision!r}; known: {list(PRECISIONS)}")
    if granularity not in GRANULARITIES:
        raise TensorError(
            f"unknown granularity {granularity!r}; known: {list(GRANULARITIES)}"
        )
    per = dtype_bytes(precision)
    total = 0.0
    for t in tensors:
        total += t.parameters * per
        if precision == "int8":
            groups = t.channels if granularity == "per_channel" else 1
            total += groups * (SCALE_BYTES + ZERO_BYTES)
    return int(total)


def effective_bits(tensors: Sequence[Tensor], precision: str = "fp32",
                   granularity: str = "per_tensor") -> float:
    n = total_parameters(tensors)
    if n <= 0:
        raise TensorError("no parameters to average bits over")
    return round(bytes_stored(tensors, precision, granularity) * 8.0 / n, 4)


def precision_row(model_name: str, config: Mapping[str, Any],
                  tensors: Sequence[Tensor],
                  calibration_values: Sequence[float],
                  all_values: Sequence[float]) -> dict[str, Any]:
    label = config.get("label")
    if not label:
        raise TensorError("a configuration needs a non-empty label")
    precision = config.get("precision", "fp32")
    granularity = config.get("granularity", "per_tensor")
    symmetric = config.get("symmetric", True)
    clip = config.get("clip", "minmax")
    percentile = config.get("percentile", DEFAULT_PERCENTILE)
    calibration = config.get("calibration", "all")

    if precision == "int8":
        qs = [
            quantize_tensor(t, DEFAULT_BITS, granularity, symmetric, clip, percentile)
            for t in tensors
        ]
        after = [dequantize(q) for q in qs]
        scale_count = sum(q.scale_count for q in qs)
    elif precision == "fp16":
        after = [to_fp16(t) for t in tensors]
        scale_count = 0
    else:
        after = list(tensors)
        scale_count = 0

    acts = as_tensor("activations", all_values)
    if precision == "int8":
        rlo, rhi = _range_of(calibration_values, clip, percentile, DEFAULT_BITS)
        qa = quantize_tensor(
            acts, DEFAULT_BITS, "per_tensor", False, clip, percentile,
            given_range=(rlo, rhi),
        )
        act_after = dequantize(qa)
        clipped = qa.clipped_fraction
    else:
        rlo, rhi = min(acts.data), max(acts.data)
        act_after = to_fp16(acts) if precision == "fp16" else acts
        clipped = 0.0

    return {
        "model": str(model_name),
        "label": label,
        "precision": precision,
        "granularity": granularity if precision == "int8" else "n/a",
        "symmetric": symmetric if precision == "int8" else None,
        "calibration": calibration if precision == "int8" else "not calibrated",
        "clip": clip if precision == "int8" else "n/a",
        "parameters": total_parameters(tensors),
        "weight_error": quantization_error(tensors, after)["relative"],
        "activation_error": quantization_error([acts], [act_after])["relative"],
        "clipped_fraction": clipped,
        "activation_range": [round(float(rlo), 8), round(float(rhi), 8)],
        "scale_count": scale_count,
        "bytes_stored": bytes_stored(tensors, precision, granularity),
        "effective_bits": effective_bits(tensors, precision, granularity),
    }


def pareto_front(points: Sequence[Mapping[str, Any]],
                 objectives: Mapping[str, float]) -> tuple[int, ...]:
    pts = list(points)
    if not pts or not objectives:
        raise TensorError("pareto_front needs at least one point and one objective")
    for k, pt in enumerate(pts):
        missing = [name for name in objectives if name not in pt]
        if missing:
            raise TensorError(f"point {k} has no {missing}")
    front: list[int] = []
    for i, a in enumerate(pts):
        beaten = False
        for j, b in enumerate(pts):
            if i == j:
                continue
            better = False
            worse = False
            for name, sense in objectives.items():
                d = (float(b[name]) - float(a[name])) * float(sense)
                if d > 0.0:
                    better = True
                elif d < 0.0:
                    worse = True
            if better and not worse:
                beaten = True
                break
        if not beaten:
            front.append(i)
    return tuple(front)
