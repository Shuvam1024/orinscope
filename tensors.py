"""Weight tensors and activation samples, small enough to reason about.

No torch, no numpy. Which weights a prune removes and which codes a quantizer
picks is arithmetic that can be done without a framework.

## Why the values are generated rather than shipped

A model description names its tensors and shapes and carries a seed. The
values are produced here by a linear congruential generator whose constants
are written down in `_LCG_*` below, so every machine gets the same floats to
eight decimal places and two runs are the same experiment.

The generator is not a good source of random numbers and does not need to be.
It needs to be identical everywhere and to produce channels with visibly
different ranges, which is what `_channel_scale` is for.

## What a Tensor is not

It is not a torch tensor. It is a shape and a flat tuple in row-major (C)
order, the layout PyTorch uses for a convolution weight
`[C_out, C_in, kH, kW]`. Output channel `c` occupies the contiguous run of
`stride = C_in·kH·kW` values starting at `c·stride`, so removing a channel is
deleting a contiguous slice, and per-channel quantization gives each slice its
own scale.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = "1.0"

# Bytes per stored element. `int4` is listed so the table shows where the
# ladder goes past eight bits; nothing here quantizes to four.
DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}

# One index per stored sparse value, four bytes wide. A real CSR layout also
# carries a row-pointer array, which is small and which is not counted.
INDEX_BYTES = 4

# What one scale and one zero point cost on disk: a float32 scale and an int32
# zero point. TensorRT stores both per channel for a convolution, which is why
# per-channel quantization is not free.
SCALE_BYTES = 4
ZERO_BYTES = 4

# glibc's constants. Chosen because they are easy to look up and check, not
# because they are good.
_LCG_A = 1103515245
_LCG_C = 12345
_LCG_M = 2 ** 31

# Activation samples are drawn from four input classes of increasing width,
# enough that calibrating on one class clips visibly.
CLASSES = 4


class TensorError(ValueError):
    """A description that cannot be turned into a tensor or a sample.

    Raised, not returned. Elsewhere a problem is reported as a finding with a
    status; here the object under discussion does not exist, so there is
    nothing to report about.
    """


@dataclass(frozen=True)
class Tensor:
    """A named dense weight tensor in row-major order.

    Frozen on purpose. Every operation returns a new object rather than
    modifying one, so a report can hold a tensor and its pruned or
    dequantized twin at once and neither can be the other by accident.
    """

    name: str
    shape: tuple[int, ...]
    data: tuple[float, ...]
    dtype: str = "fp32"

    def __post_init__(self) -> None:
        if not self.shape or any(d <= 0 for d in self.shape):
            raise TensorError(f"{self.name}: shape {self.shape} is not a shape")
        if self.dtype not in DTYPE_BYTES:
            raise TensorError(f"{self.name}: unknown dtype {self.dtype!r}")
        if len(self.data) != elements(self.shape):
            raise TensorError(
                f"{self.name}: shape {self.shape} wants {elements(self.shape)} "
                f"values, got {len(self.data)}"
            )

    @property
    def parameters(self) -> int:
        """How many numbers this tensor has room for. A property of the shape;
        it does not change when values are set to zero."""
        return elements(self.shape)

    @property
    def channels(self) -> int:
        """Output channels — the size of axis 0."""
        return self.shape[0]

    @property
    def channel_stride(self) -> int:
        """How many values one output channel occupies."""
        return elements(self.shape[1:]) if len(self.shape) > 1 else 1


@dataclass(frozen=True)
class Sample:
    """One recorded activation vector, at one layer, for one input.

    `cls` is which of the `CLASSES` input classes produced it. Real activation
    records do not carry a label; these do, so a calibration set can be
    described by which classes it includes.
    """

    layer: str
    cls: int
    data: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.data:
            raise TensorError(f"{self.layer}: an empty activation sample")
        if not 0 <= self.cls < CLASSES:
            raise TensorError(
                f"{self.layer}: class {self.cls} is not in 0..{CLASSES - 1}"
            )


def elements(shape: Sequence[int]) -> int:
    """The product of a shape."""
    n = 1
    for d in shape:
        n *= int(d)
    return n


def dtype_bytes(dtype: str) -> float:
    """Bytes per element, or a TensorError naming the ones that exist."""
    try:
        return DTYPE_BYTES[dtype]
    except KeyError:
        raise TensorError(
            f"unknown dtype {dtype!r}; known: {sorted(DTYPE_BYTES)}"
        ) from None


def _lcg(seed: int) -> Iterable[float]:
    """An endless stream of floats in (-1, 1), identical on every machine."""
    x = seed % _LCG_M
    while True:
        x = (_LCG_A * x + _LCG_C) % _LCG_M
        yield (x / _LCG_M) * 2.0 - 1.0


def _channel_scale(c: int, total: int) -> float:
    """A per-output-channel multiplier, increasing with the channel index.

    Channel 0 is the smallest and channel C-1 the largest, every time. That
    gives channel pruning real differences in norm to rank, and gives one
    scale for the whole tensor a range set by the widest channel, too coarse
    for the narrowest. Real networks often look like this too.
    """
    return 0.20 + 0.90 * (c + 1) / total


def _class_scale(cls: int) -> float:
    """How wide class `cls`'s activations are, relative to class 0.

    1.0, 2.0, 3.5, 5.0. Class 0 is the narrow one, so calibrating on class 0
    only is the pathological choice. The spread is exaggerated on purpose so
    the clipping it causes is visible in one table.
    """
    return (1.0, 2.0, 3.5, 5.0)[cls % CLASSES]


def materialise(name: str, shape: Sequence[int], seed: int,
                dtype: str = "fp32") -> Tensor:
    """Build the tensor a model description names.

    Deterministic in `(shape, seed)` and in nothing else. Two tensors in the
    same model get different seeds — see `load_model` — so that a network is
    not four copies of one weight.
    """
    shape = tuple(int(d) for d in shape)
    n = elements(shape)
    stride = elements(shape[1:]) if len(shape) > 1 else 1
    gen = _lcg(seed)
    vals = []
    for i in range(n):
        v = next(gen)
        vals.append(round(v * _channel_scale(i // stride, shape[0]), 8))
    return Tensor(name=name, shape=shape, data=tuple(vals), dtype=dtype)


def materialise_samples(layer: str, width: int, count: int,
                        seed: int) -> tuple[Sample, ...]:
    """`count` activation samples of `width` values each, cycling the classes.

    Sample `i` belongs to class `i % CLASSES`, so a `count` that is a multiple
    of `CLASSES` gives a balanced set.

    Activations are one-sided, as they are after a ReLU: `abs()` of the
    generator's output scaled by the class width, with a minimum at or near
    zero. An asymmetric quantizer earns its zero point on exactly this
    distribution, and a symmetric one wastes half its codes.
    """
    gen = _lcg(seed)
    out: list[Sample] = []
    for i in range(int(count)):
        cls = i % CLASSES
        scale = _class_scale(cls)
        vals = tuple(round(abs(next(gen)) * scale, 8) for _ in range(int(width)))
        out.append(Sample(layer=layer, cls=cls, data=vals))
    return tuple(out)


def load_model(path: str | Path) -> dict[str, Any]:
    """Read a model description, materialise its tensors and its samples.

    Returns `{"name", "source", "dtype", "seed", "tensors", "activations",
    "notes"}`. Raises TensorError on anything malformed, including a
    description whose `schema_version` this file does not know. A silent
    version skew in the file that decides what the weights are would make two
    reports incomparable without either being wrong.
    """
    path = Path(path)
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise TensorError(f"{path}: not JSON — {exc}") from None
    except OSError as exc:
        raise TensorError(f"{path}: cannot read — {exc}") from None

    if not isinstance(doc, dict):
        raise TensorError(f"{path}: top level is {type(doc).__name__}, want object")
    got = doc.get("schema_version")
    if got != SCHEMA_VERSION:
        raise TensorError(
            f"{path}: schema_version {got!r}, this package speaks "
            f"{SCHEMA_VERSION!r}"
        )
    for key in ("name", "seed", "tensors"):
        if key not in doc:
            raise TensorError(f"{path}: no {key!r}")
    if not isinstance(doc["tensors"], list) or not doc["tensors"]:
        raise TensorError(f"{path}: 'tensors' must be a non-empty list")

    dtype = doc.get("dtype", "fp32")
    dtype_bytes(dtype)
    base = int(doc["seed"])
    tensors = []
    for i, spec in enumerate(doc["tensors"]):
        if not isinstance(spec, dict) or "name" not in spec or "shape" not in spec:
            raise TensorError(f"{path}: tensor {i} needs 'name' and 'shape'")
        shape = spec["shape"]
        if not isinstance(shape, list) or not shape:
            raise TensorError(f"{path}: tensor {spec.get('name')} has no shape")
        # The seed is offset by the tensor's position, so the tensors of one
        # model differ from each other and the model as a whole still depends
        # on one number in the file.
        tensors.append(materialise(spec["name"], shape, base + 7919 * i, dtype))

    acts: list[Sample] = []
    for j, spec in enumerate(doc.get("activations", [])):
        if not isinstance(spec, dict):
            raise TensorError(f"{path}: activations[{j}] is not an object")
        for key in ("layer", "width", "samples"):
            if key not in spec:
                raise TensorError(f"{path}: activations[{j}] has no {key!r}")
        if int(spec["width"]) <= 0 or int(spec["samples"]) <= 0:
            raise TensorError(
                f"{path}: activations[{j}] wants a positive width and count"
            )
        acts.extend(
            materialise_samples(
                str(spec["layer"]), int(spec["width"]), int(spec["samples"]),
                base + 104729 * (j + 1),
            )
        )

    return {
        "name": doc["name"],
        "source": doc.get("source", str(path)),
        "dtype": dtype,
        "seed": base,
        "tensors": tensors,
        "activations": tuple(acts),
        "notes": list(doc.get("notes", [])),
    }


def total_parameters(tensors: Sequence[Tensor]) -> int:
    """Parameters across a list of tensors. A shape fact, not a value fact."""
    return sum(t.parameters for t in tensors)


def samples_for(activations: Sequence[Sample], layer: str) -> tuple[Sample, ...]:
    """Every sample recorded at `layer`, in the order they were made."""
    return tuple(s for s in activations if s.layer == layer)


def layers(activations: Sequence[Sample]) -> tuple[str, ...]:
    """The layer names that have activation samples, first-seen order."""
    seen: list[str] = []
    for s in activations:
        if s.layer not in seen:
            seen.append(s.layer)
    return tuple(seen)
