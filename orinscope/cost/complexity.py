"""Static cost of a graph, computed from its description alone.

* parameters: learnable values (conv/linear weights and biases, BN gamma/beta)
* stored bytes: parameters plus BN running mean/variance buffers
* peak activation memory: a liveness pass that frees each tensor after its
  last consumer runs
* MACs, then FLOPs under a named convention
* arithmetic intensity: FLOPs per byte moved, assuming every input, weight,
  buffer and output crosses DRAM exactly once (a roofline lower bound on traffic)
"""

from __future__ import annotations

from math import prod
from typing import Any

from orinscope.cost.graph import Graph, Layer

FLOP_CONVENTIONS = {"mac_is_two_flops": 2, "mac_is_one_flop": 1}


def layer_params(ly: Layer) -> tuple[int, int]:
    """(learnable parameters, non-learnable buffers) for one layer."""
    if ly.op == "conv":
        cin = ly.in_shapes[0][1]
        k = ly.attr("kernel", 3)
        w = ly.attrs["out_channels"] * (cin // ly.attr("groups", 1)) * k * k
        return w + (ly.attrs["out_channels"] if ly.attr("bias", False) else 0), 0
    if ly.op == "linear":
        fin, fout = ly.in_shapes[0][-1], ly.attrs["out_features"]
        return fin * fout + (fout if ly.attr("bias", True) else 0), 0
    if ly.op == "bn":
        c = ly.in_shapes[0][1]
        return 2 * c, 2 * c
    return 0, 0


def layer_macs(ly: Layer) -> int:
    if ly.op == "conv":
        cin = ly.in_shapes[0][1]
        k = ly.attr("kernel", 3)
        return prod(ly.out_shape) * (cin // ly.attr("groups", 1)) * k * k
    if ly.op == "linear":
        return prod(ly.out_shape) * ly.in_shapes[0][-1]
    return 0


def peak_activation_elements(g: Graph) -> dict[str, Any]:
    last_use: dict[str, int] = {"input": -1}
    for i, ly in enumerate(g.layers):
        for t in ly.inputs:
            last_use[t] = i
    live = {"input": prod(g.input_shape)}
    peak, peak_at = live["input"], "input"
    for i, ly in enumerate(g.layers):
        live[ly.name] = prod(ly.out_shape)  # output allocated while inputs are still held
        total = sum(live.values())
        if total > peak:
            peak, peak_at = total, ly.name
        for t in list(live):
            if last_use.get(t, i) <= i and t != ly.name:
                del live[t]
    return {"elements": peak, "at_layer": peak_at}


def analyze(g: Graph, convention: str = "mac_is_two_flops") -> dict[str, Any]:
    if convention not in FLOP_CONVENTIONS:
        raise ValueError(f"unknown FLOP convention {convention!r}; use one of {sorted(FLOP_CONVENTIONS)}")
    per = FLOP_CONVENTIONS[convention]
    b = g.dtype_bytes
    rows = []
    tot_params = tot_buffers = tot_macs = 0
    tot_traffic = 0.0
    for ly in g.layers:
        p, buf = layer_params(ly)
        macs = layer_macs(ly)
        traffic = (sum(prod(s) for s in ly.in_shapes) + p + buf + prod(ly.out_shape)) * b
        flops = macs * per
        rows.append(
            {
                "layer": ly.name,
                "op": ly.op,
                "out_shape": list(ly.out_shape),
                "params": p,
                "buffers": buf,
                "macs": macs,
                "flops": flops,
                "bytes_moved": traffic,
                "intensity_flops_per_byte": flops / traffic if traffic else 0.0,
            }
        )
        tot_params += p
        tot_buffers += buf
        tot_macs += macs
        tot_traffic += traffic
    peak = peak_activation_elements(g)
    return {
        "model": g.name,
        "dtype": g.dtype,
        "flop_convention": convention,
        "params": tot_params,
        "stored_bytes": (tot_params + tot_buffers) * b,
        "peak_activation_bytes": peak["elements"] * b,
        "peak_activation_at": peak["at_layer"],
        "macs": tot_macs,
        "flops": tot_macs * per,
        "intensity_flops_per_byte": tot_macs * per / tot_traffic if tot_traffic else 0.0,
        "layers": rows,
    }


def ridge_point(peak_flops: float, bandwidth_bytes_s: float) -> float:
    """Intensity (FLOP/byte) where a roofline turns from memory-bound to compute-bound."""
    if peak_flops <= 0 or bandwidth_bytes_s <= 0:
        raise ValueError("peak FLOP/s and bandwidth must be positive")
    return peak_flops / bandwidth_bytes_s
