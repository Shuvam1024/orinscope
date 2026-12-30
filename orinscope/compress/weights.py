"""Weight sets to compress.

A :class:`WeightSet` is an ordered mapping of tensor name to array. It can be
generated reproducibly from a JSON spec (a fixture with realistic per-channel
spread, used by the tests and demos) or loaded from an `.npz` file, for
example one exported from a PyTorch `state_dict`.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class WeightSet:
    name: str
    tensors: OrderedDict[str, np.ndarray]
    source: str

    @property
    def params(self) -> int:
        return int(sum(t.size for t in self.tensors.values()))

    def copy(self) -> WeightSet:
        return WeightSet(self.name, OrderedDict((k, v.copy()) for k, v in self.tensors.items()), self.source)


@dataclass
class ActivationSet:
    """Calibration activations for one layer, tagged with the class that produced them."""

    values: np.ndarray  # (samples, features)
    labels: np.ndarray  # (samples,)

    def subset(self, policy: str) -> np.ndarray:
        classes = np.unique(self.labels)
        spread = {c: float(np.abs(self.values[self.labels == c]).max()) for c in classes}
        if policy == "all":
            return self.values
        if policy == "first_8":
            return self.values[:8]
        if policy == "two_class":
            keep = sorted(classes, key=spread.get)[-2:]
            return self.values[np.isin(self.labels, keep)]
        if policy == "narrowest_class":
            return self.values[self.labels == min(classes, key=spread.get)]
        raise ValueError(f"unknown calibration policy {policy!r}")


CALIBRATION_POLICIES = ("all", "two_class", "first_8", "narrowest_class")


def generate(spec: dict[str, Any]) -> WeightSet:
    """Generate a fixture: Gaussian weights with a spread of per-output-channel scales.

    Channel scales run from 0.1x to 1x across output channels (shuffled), so
    channel magnitudes differ the way they do in trained networks and L2
    channel pruning has something to choose between.
    """
    rng = np.random.default_rng(spec.get("seed", 0))
    tensors: OrderedDict[str, np.ndarray] = OrderedDict()
    for t in spec["tensors"]:
        shape = tuple(t["shape"])
        fan_in = int(np.prod(shape[1:])) if len(shape) > 1 else shape[0]
        w = rng.standard_normal(shape).astype(np.float32) * np.float32(np.sqrt(2.0 / fan_in))
        scales = rng.permutation(np.linspace(0.1, 1.0, shape[0])).astype(np.float32)
        w *= scales.reshape((-1,) + (1,) * (len(shape) - 1))
        tensors[t["name"]] = w
    return WeightSet(spec["name"], tensors, f"generated from seed {spec.get('seed', 0)}")


def generate_activations(features: int, per_class: int = 16, class_scales=(0.25, 0.5, 1.0, 4.0), seed: int = 0) -> ActivationSet:
    """Post-ReLU-like activations whose range depends on the class."""
    rng = np.random.default_rng(seed)
    vals, labels = [], []
    for c, s in enumerate(class_scales):
        vals.append(np.abs(rng.standard_normal((per_class, features))).astype(np.float32) * s)
        labels.append(np.full(per_class, c))
    order = rng.permutation(per_class * len(class_scales))
    return ActivationSet(np.concatenate(vals)[order], np.concatenate(labels)[order])


def load_spec(path: str | Path) -> WeightSet:
    return generate(json.loads(Path(path).read_text()))


def load_npz(path: str | Path) -> WeightSet:
    data = np.load(path)
    tensors = OrderedDict((k, np.asarray(data[k], dtype=np.float32)) for k in data.files if data[k].ndim >= 2)
    return WeightSet(Path(path).stem, tensors, str(path))


def load(path: str | Path) -> WeightSet:
    return load_npz(path) if str(path).endswith(".npz") else load_spec(path)
