"""Run a workload N times and time each iteration.

GPU work is asynchronous: a kernel launch returns long before the kernel
finishes. Each iteration therefore calls the workload's `sync` before the
clock stops, otherwise the timings measure launch overhead, not inference.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


class Workload(Protocol):
    name: str

    def setup(self) -> None: ...

    def step(self) -> Any: ...

    def sync(self) -> None: ...


@dataclass
class CallableWorkload:
    """Wrap any function; `sync` defaults to a no-op for CPU work."""

    fn: Callable[[], Any]
    name: str = "callable"
    sync_fn: Callable[[], None] | None = None

    def setup(self) -> None:
        pass

    def step(self) -> Any:
        return self.fn()

    def sync(self) -> None:
        if self.sync_fn:
            self.sync_fn()


def time_iterations(work: Workload, iterations: int, clock: Callable[[], int] = time.perf_counter_ns) -> list[float]:
    """Return per-iteration wall time in milliseconds, synchronized at both ends."""
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    work.setup()
    samples: list[float] = []
    for _ in range(iterations):
        work.sync()
        start = clock()
        work.step()
        work.sync()
        samples.append((clock() - start) / 1e6)
    return samples


class TorchVisionWorkload:
    """A torchvision classifier on CUDA (or CPU), fed a fixed random batch."""

    def __init__(self, model: str = "resnet18", batch: int = 1, size: int = 224, device: str | None = None, half: bool = False):
        self.model_name, self.batch, self.size, self.half = model, batch, size, half
        self.device = device
        self.name = f"torchvision.{model} b{batch} {size}px" + (" fp16" if half else "")

    def setup(self) -> None:
        import torch
        import torchvision

        self._torch = torch
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = getattr(torchvision.models, self.model_name)(weights=None).eval().to(self.device)
        x = torch.randn(self.batch, 3, self.size, self.size, device=self.device)
        if self.half:
            net, x = net.half(), x.half()
        self._net, self._x = net, x

    def step(self) -> Any:
        with self._torch.inference_mode():
            return self._net(self._x)

    def sync(self) -> None:
        if self.device == "cuda":
            self._torch.cuda.synchronize()
