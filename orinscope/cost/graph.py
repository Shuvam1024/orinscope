"""A tiny layer graph with shape inference.

A graph is a list of layers in execution order. Each layer names its inputs
(earlier layers, or `"input"`), and its output shape is inferred, so a JSON
description only needs the hyper-parameters a person would write down.

Supported ops: conv, bn, relu, add, maxpool, avgpool, gap (global average
pool), flatten, linear.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import prod
from pathlib import Path
from typing import Any

DTYPE_BYTES = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "int8": 1.0, "int4": 0.5}
OPS = {"conv", "bn", "relu", "add", "maxpool", "avgpool", "gap", "flatten", "linear"}


class GraphError(ValueError):
    pass


@dataclass
class Layer:
    name: str
    op: str
    inputs: list[str]
    attrs: dict[str, Any] = field(default_factory=dict)
    in_shapes: list[tuple[int, ...]] = field(default_factory=list)
    out_shape: tuple[int, ...] = ()

    def attr(self, key: str, default: Any = None) -> Any:
        return self.attrs.get(key, default)


@dataclass
class Graph:
    name: str
    input_shape: tuple[int, ...]
    layers: list[Layer]
    dtype: str = "fp32"

    @property
    def dtype_bytes(self) -> float:
        return DTYPE_BYTES[self.dtype]

    def shape_of(self, tensor: str) -> tuple[int, ...]:
        if tensor == "input":
            return self.input_shape
        for ly in self.layers:
            if ly.name == tensor:
                return ly.out_shape
        raise GraphError(f"unknown tensor {tensor!r}")


def _conv_out(size: int, k: int, s: int, p: int) -> int:
    out = (size + 2 * p - k) // s + 1
    if out < 1:
        raise GraphError(f"kernel {k} stride {s} pad {p} leaves no output from size {size}")
    return out


def infer_shape(ly: Layer) -> tuple[int, ...]:
    x = ly.in_shapes[0]
    if ly.op == "conv":
        n, c, h, w = x
        k, s = ly.attr("kernel", 3), ly.attr("stride", 1)
        p = ly.attr("padding", k // 2)
        groups = ly.attr("groups", 1)
        if c != ly.attr("in_channels", c) or c % groups:
            raise GraphError(f"{ly.name}: {c} input channels do not fit in_channels/groups")
        return (n, ly.attrs["out_channels"], _conv_out(h, k, s, p), _conv_out(w, k, s, p))
    if ly.op in ("bn", "relu"):
        return x
    if ly.op == "add":
        if any(s != x for s in ly.in_shapes):
            raise GraphError(f"{ly.name}: add needs equal shapes, got {ly.in_shapes}")
        return x
    if ly.op in ("maxpool", "avgpool"):
        n, c, h, w = x
        k = ly.attr("kernel", 2)
        s = ly.attr("stride", k)
        return (n, c, _conv_out(h, k, s, ly.attr("padding", 0)), _conv_out(w, k, s, ly.attr("padding", 0)))
    if ly.op == "gap":
        return (x[0], x[1], 1, 1)
    if ly.op == "flatten":
        return (x[0], prod(x[1:]))
    if ly.op == "linear":
        if x[-1] != ly.attr("in_features", x[-1]):
            raise GraphError(f"{ly.name}: expected {ly.attrs['in_features']} features, got {x[-1]}")
        return (*x[:-1], ly.attrs["out_features"])
    raise GraphError(f"{ly.name}: unsupported op {ly.op!r}")


def build_graph(spec: dict[str, Any]) -> Graph:
    layers: list[Layer] = []
    g = Graph(spec["name"], tuple(spec["input_shape"]), layers, spec.get("dtype", "fp32"))
    if g.dtype not in DTYPE_BYTES:
        raise GraphError(f"unknown dtype {g.dtype!r}")
    seen = {"input"}
    for raw in spec["layers"]:
        raw = dict(raw)
        name, op = raw.pop("name"), raw.pop("op")
        if op not in OPS:
            raise GraphError(f"{name}: unsupported op {op!r}")
        if name in seen:
            raise GraphError(f"duplicate layer name {name!r}")
        inputs = raw.pop("inputs", [layers[-1].name if layers else "input"])
        missing = [i for i in inputs if i not in seen]
        if missing:
            raise GraphError(f"{name}: inputs {missing} are not defined before it")
        ly = Layer(name, op, list(inputs), raw)
        ly.in_shapes = [g.shape_of(i) for i in inputs]
        ly.out_shape = infer_shape(ly)
        layers.append(ly)
        seen.add(name)
    return g


def load_graph(path: str | Path) -> Graph:
    return build_graph(json.loads(Path(path).read_text()))
