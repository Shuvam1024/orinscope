"""Pruning, with the storage bill kept honest.

Zeroing weights and removing them are different things. A magnitude mask
zeroes the smallest weights but leaves every tensor the same shape, so the
dense file does not shrink, and storing the mask makes it bigger. Removing
output channels changes the shapes, so the next layer's input axis shrinks
too, and the dense file really gets smaller.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import numpy as np

from orinscope.compress.weights import WeightSet

INDEX_BYTES = 4  # one int32 coordinate per stored nonzero in a sparse layout


def magnitude_mask(w: np.ndarray, ratio: float) -> np.ndarray:
    """Boolean keep-mask that zeroes the `ratio` fraction of smallest-magnitude weights."""
    if not 0.0 <= ratio < 1.0:
        raise ValueError(f"ratio {ratio} must be in [0, 1)")
    drop = int(round(ratio * w.size))
    keep = np.ones(w.size, dtype=bool)
    if drop:
        keep[np.argsort(np.abs(w).ravel(), kind="stable")[:drop]] = False
    return keep.reshape(w.shape)


def channels_to_keep(w: np.ndarray, ratio: float) -> np.ndarray:
    """Indices of output channels to keep, ranked by L2 norm (always keeps at least one)."""
    if not 0.0 <= ratio < 1.0:
        raise ValueError(f"ratio {ratio} must be in [0, 1)")
    norms = np.linalg.norm(w.reshape(w.shape[0], -1), axis=1)
    keep = max(1, w.shape[0] - int(round(ratio * w.shape[0])))
    return np.sort(np.argsort(-norms, kind="stable")[:keep])


def prune_unstructured(ws: WeightSet, ratio: float) -> tuple[WeightSet, dict[str, np.ndarray]]:
    out = ws.copy()
    masks = {}
    for name, w in out.tensors.items():
        masks[name] = magnitude_mask(w, ratio)
        w[~masks[name]] = 0.0
    return out, masks


def prune_channels(ws: WeightSet, ratio: float, protect_last: bool = True) -> WeightSet:
    """Remove output channels layer by layer and slice the following layer's inputs to match.

    The final layer's outputs (the classes) are never removed when
    `protect_last` is set. A conv feeding a linear layer through global
    pooling shrinks the linear layer's input features one-for-one.
    """
    names = list(ws.tensors)
    tensors = OrderedDict((k, v.copy()) for k, v in ws.tensors.items())
    for i, name in enumerate(names):
        if protect_last and i == len(names) - 1:
            break
        keep = channels_to_keep(tensors[name], ratio)
        tensors[name] = tensors[name][keep]
        if i + 1 < len(names):
            nxt = tensors[names[i + 1]]
            if nxt.shape[1] == ws.tensors[name].shape[0]:
                tensors[names[i + 1]] = nxt[:, keep]
    return WeightSet(ws.name, tensors, ws.source)


def storage_bytes(ws: WeightSet, form: str = "dense", dtype_bytes: float = 4.0, mask_bits: int = 1) -> float:
    """Bytes to store the weights as dense, dense plus mask, or sparse (value + index per nonzero)."""
    total = 0.0
    for w in ws.tensors.values():
        if form == "dense":
            total += w.size * dtype_bytes
        elif form == "masked":
            total += w.size * dtype_bytes + w.size * mask_bits / 8.0
        elif form == "sparse":
            total += np.count_nonzero(w) * (dtype_bytes + INDEX_BYTES)
        else:
            raise ValueError(f"unknown storage form {form!r}")
    return total


def sweep(ws: WeightSet, ratios: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 0.9)) -> list[dict[str, Any]]:
    """Prune at each ratio both ways and account for what actually changed."""
    base_params = ws.params
    base_dense = storage_bytes(ws, "dense")
    rows = []
    for r in ratios:
        masked, _ = prune_unstructured(ws, r)
        zeros = sum(int((w == 0).sum()) for w in masked.tensors.values())
        rows.append(
            {
                "ratio": r,
                "method": "magnitude mask",
                "removal": "zeroed (shape unchanged)",
                "params": masked.params,
                "param_reduction": 1 - masked.params / base_params,
                "zero_fraction": zeros / masked.params,
                "bytes_dense": storage_bytes(masked, "dense"),
                "bytes_masked": storage_bytes(masked, "masked"),
                "bytes_sparse": storage_bytes(masked, "sparse"),
                "dense_vs_original": storage_bytes(masked, "dense") / base_dense,
            }
        )
        removed = prune_channels(ws, r)
        rows.append(
            {
                "ratio": r,
                "method": "L2 channel removal",
                "removal": "structurally removed",
                "params": removed.params,
                "param_reduction": 1 - removed.params / base_params,
                "zero_fraction": sum(int((w == 0).sum()) for w in removed.tensors.values()) / removed.params,
                "bytes_dense": storage_bytes(removed, "dense"),
                "bytes_masked": None,
                "bytes_sparse": storage_bytes(removed, "sparse"),
                "dense_vs_original": storage_bytes(removed, "dense") / base_dense,
                "shapes": {k: list(v.shape) for k, v in removed.tensors.items()},
            }
        )
    return rows
