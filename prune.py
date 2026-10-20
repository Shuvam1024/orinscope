"""Pruning, and an accounting of what each kind of pruning actually removed.

Zeroing 90% of a tensor's values and deleting 90% of its output channels can
report the same sparsity. Only the second changes a shape, a parameter count,
or the size of a dense file. Every row this module produces keeps the
requested ratio next to the reduction that was achieved, so the two cannot be
confused.
"""

from __future__ import annotations

from typing import Any, Sequence

from tensors import (
    INDEX_BYTES,
    Tensor,
    TensorError,
    dtype_bytes,
    total_parameters,
)

# What "removed" can mean, from weakest to strongest.
REMOVALS = ("masked", "patterned", "stored sparse", "structurally absent")

STORAGE_FORMS = ("dense", "masked", "sparse")

# Fine-grained pruning in a framework leaves a mask behind; channel pruning
# leaves a smaller dense tensor. `sweep_model` uses this unless told otherwise.
GRANULARITY_STORAGE = {"fine": "masked", "channel": "dense"}

GRANULARITIES = tuple(GRANULARITY_STORAGE)

# A layer with no output channels is a broken layer, not a smaller one.
MIN_CHANNELS = 1

# N:M sparsity, the 2:4 pattern Ampere sparse tensor cores accept.
NM_N, NM_M = 2, 4


def _drop_count(n: int, ratio: float) -> int:
    if not 0.0 <= ratio <= 1.0:
        raise TensorError(f"ratio {ratio} is not in [0, 1]")
    return max(0, min(int(n), int(int(n) * float(ratio) + 0.5)))


def _smallest_indices(values: Sequence[float], k: int) -> tuple[int, ...]:
    if k <= 0:
        return ()
    order = sorted(range(len(values)), key=lambda i: (abs(values[i]), i))
    return tuple(sorted(order[:k]))


def _group_scores(t: Tensor, p: float = 2.0) -> tuple[float, ...]:
    if p <= 0:
        raise TensorError(f"p must be positive, got {p}")
    scores = []
    for c in range(t.channels):
        lo, hi = _channel_slice(t, c)
        acc = 0.0
        for v in t.data[lo:hi]:
            acc += abs(v) ** p
        scores.append(round(acc ** (1.0 / p), 10))
    return tuple(scores)


def _channel_slice(t: Tensor, c: int) -> tuple[int, int]:
    if not 0 <= c < t.channels:
        raise TensorError(f"{t.name}: no channel {c} in {t.channels}")
    stride = t.channel_stride
    return c * stride, (c + 1) * stride


# ---------------------------------------------------------------------------
# Fine-grained criterion
# ---------------------------------------------------------------------------

def magnitude_mask(t: Tensor, ratio: float) -> tuple[int, ...]:
    """1 to keep and 0 to zero, element by element, by smallest `|w|`.

    Exactly `_drop_count(n, ratio)` elements go. The threshold is whatever
    value that turns out to be, taken per tensor.
    """
    n = len(t.data)
    k = _drop_count(n, ratio)
    drop = set(_smallest_indices(t.data, k))
    return tuple(0 if i in drop else 1 for i in range(n))


# ---------------------------------------------------------------------------
# Structured criterion
# ---------------------------------------------------------------------------

def channel_keep(t: Tensor, ratio: float, p: float = 2.0) -> tuple[int, ...]:
    """Output channels that survive, ascending, ranked by their Lp norm.

    At least `MIN_CHANNELS` survive. A 90% request on a 4-channel tensor
    keeps one channel, and the row records an achieved 75%.
    """
    scores = _group_scores(t, p)
    drop_n = min(_drop_count(t.channels, ratio), t.channels - MIN_CHANNELS)
    drop = set(_smallest_indices(scores, drop_n))
    return tuple(c for c in range(t.channels) if c not in drop)


# ---------------------------------------------------------------------------
# Masking: values become zero, nothing changes shape
# ---------------------------------------------------------------------------

def apply_mask(t: Tensor, mask: Sequence[int]) -> Tensor:
    """`t` with the masked elements set to zero. Same shape, same name.

    A dense kernel fetches and multiplies these zeros exactly as before.
    """
    if len(mask) != len(t.data):
        raise TensorError(
            f"{t.name}: mask has {len(mask)} entries, tensor has {len(t.data)}"
        )
    data = tuple(v if m == 1 else 0.0 for v, m in zip(t.data, mask))
    return Tensor(name=t.name, shape=t.shape, data=data, dtype=t.dtype)


# ---------------------------------------------------------------------------
# Channel removal: axis 0 shrinks
# ---------------------------------------------------------------------------

def drop_channels(t: Tensor, keep: Sequence[int]) -> Tensor:
    """A smaller dense tensor holding only the kept output channels.

    The next layer's input axis is not adjusted. Tensors are pruned and
    accounted for one at a time, so the rows never claim the network still
    runs end to end.
    """
    if not keep:
        raise TensorError(f"{t.name}: keep is empty")
    if len(set(keep)) != len(keep):
        raise TensorError(f"{t.name}: keep has duplicate channels")
    for c in keep:
        if not 0 <= c < t.channels:
            raise TensorError(f"{t.name}: no channel {c} in {t.channels}")
    data: list[float] = []
    for c in sorted(keep):
        lo = c * t.channel_stride
        hi = (c + 1) * t.channel_stride
        data.extend(t.data[lo:hi])
    shape = (len(keep),) + tuple(t.shape[1:])
    return Tensor(name=t.name, shape=shape, data=tuple(data), dtype=t.dtype)


# ---------------------------------------------------------------------------
# Bytes on disk
# ---------------------------------------------------------------------------

def bytes_stored(tensors: Sequence[Tensor], storage: str = "dense",
                 mask_encoding: str = "framework") -> int:
    """Bytes these tensors occupy on disk under one storage form.

      `dense`   parameters x dtype bytes.
      `masked`  dense, plus the mask. `framework` prices the mask as a second
                tensor in the weight's dtype, which is what a framework keeps
                until the mask is folded in; `bitmap` prices it at one bit
                per weight.
      `sparse`  nonzeros x dtype bytes, plus one INDEX_BYTES index per value.
                A CSR row-pointer array is not counted.
    """
    if storage not in STORAGE_FORMS:
        raise TensorError(f"unknown storage {storage!r}; known: {list(STORAGE_FORMS)}")
    if mask_encoding not in ("framework", "bitmap"):
        raise TensorError(
            f"unknown mask_encoding {mask_encoding!r}; known: ['framework', 'bitmap']"
        )
    total = 0
    for t in tensors:
        n = t.parameters
        db = dtype_bytes(t.dtype)
        if storage == "dense":
            total += n * db
        elif storage == "masked":
            mask_bytes = n * db if mask_encoding == "framework" else (n + 7) // 8
            total += n * db + mask_bytes
        else:
            nnz = sum(1 for v in t.data if v != 0.0)
            total += nnz * db + nnz * INDEX_BYTES
    return int(total)


# ---------------------------------------------------------------------------
# One accounting row
# ---------------------------------------------------------------------------

def sparsity_row(model: str, ratio: float, granularity: str,
                 before: Sequence[Tensor], after: Sequence[Tensor],
                 storage: str = "dense",
                 mask_encoding: str = "framework") -> dict[str, Any]:
    """What one prune asked for and what it got.

    Read `nominal_ratio` beside `achieved_reduction`. For a channel prune the
    zeroed fraction and the achieved reduction agree. For a 60% mask they are
    0.60 and 0.00.
    """
    if granularity not in GRANULARITIES:
        raise TensorError(
            f"unknown granularity {granularity!r}; known: {list(GRANULARITIES)}"
        )
    p_before = total_parameters(before)
    p_after = total_parameters(after)
    nonzeros = sum(1 for t in after for v in t.data if v != 0.0)
    zeroed = p_after - nonzeros
    return {
        "model": model,
        "granularity": granularity,
        "storage": storage,
        "mask_encoding": mask_encoding if storage == "masked" else None,
        "nominal_ratio": ratio,
        "values_zeroed": zeroed,
        "zeroed_fraction": round(zeroed / p_before, 6),
        "parameters_before": p_before,
        "parameters_after": p_after,
        "achieved_reduction": round(1.0 - p_after / p_before, 6),
        "bytes_dense": bytes_stored(before, storage="dense"),
        "bytes_stored": bytes_stored(after, storage=storage, mask_encoding=mask_encoding),
        "removal": classify_removal(before, after, storage=storage),
    }


# ---------------------------------------------------------------------------
# Which removal it was
# ---------------------------------------------------------------------------

def classify_removal(before: Sequence[Tensor], after: Sequence[Tensor],
                     storage: str = "dense") -> str:
    """Name the removal. The strongest true claim wins.

      1. A changed shape is `structurally absent`, whatever the storage.
      2. Written sparse is `stored sparse`.
      3. No zeros at all is `dense`: nothing was removed.
      4. Every block of `NM_M` holding at most `NM_N` nonzeros is `patterned`.
         High sparsity can satisfy 2:4 by accident; this reports the values,
         not an intent.
      5. Anything else with zeros is `masked`.
    """
    if any(b.shape != a.shape for b, a in zip(before, after)) or len(before) != len(after):
        return "structurally absent"
    if storage == "sparse":
        return "stored sparse"
    if not any(v == 0.0 for t in after for v in t.data):
        return "dense"
    patterned = True
    for t in after:
        if len(t.data) % NM_M != 0:
            patterned = False
            break
        for i in range(0, len(t.data), NM_M):
            if sum(1 for v in t.data[i : i + NM_M] if v != 0.0) > NM_N:
                return "masked"
    if patterned:
        return "patterned"
    return "masked"


# ---------------------------------------------------------------------------
# A whole sweep
# ---------------------------------------------------------------------------

def sweep_model(model: dict[str, Any], ratios: Sequence[float],
                granularities: Sequence[str] = GRANULARITIES,
                storage: str | None = None,
                mask_encoding: str = "framework",
                p: float = 2.0) -> list[dict[str, Any]]:
    """Prune one model at every ratio under every granularity.

    Rows are ordered by granularity, then ratio ascending. `storage=None`
    uses `GRANULARITY_STORAGE`; passing a form overrides both. Include ratio
    0.0: it is the baseline every other row is compared against.
    """
    base = model["tensors"]
    rows: list[dict[str, Any]] = []
    for g in granularities:
        form = storage or GRANULARITY_STORAGE[g]
        for r in sorted(ratios):
            if g == "fine":
                after = [apply_mask(t, magnitude_mask(t, r)) for t in base]
            else:
                after = [drop_channels(t, channel_keep(t, r, p)) for t in base]
            rows.append(
                sparsity_row(
                    model["name"], r, g, base, after,
                    storage=form, mask_encoding=mask_encoding,
                )
            )
    return rows
