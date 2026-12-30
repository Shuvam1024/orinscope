"""Is the software stack the one the board needs?

On a Jetson the common failure is quiet: a stock PyPI PyTorch wheel imports
fine and then cannot see the GPU, or a virtual environment hides the system
TensorRT bindings. Each probe reports what it found and flags those cases.
"""

from __future__ import annotations

import importlib
import json
import platform
import re
import sys as _sys
from collections.abc import Callable
from typing import Any

from orinscope.core.provenance import Reading, measured, unknown
from orinscope.device.system import System

Importer = Callable[[str], Any]


def _import(name: str) -> Any:
    return importlib.import_module(name)


def python_runtime() -> Reading:
    in_venv = _sys.prefix != getattr(_sys, "base_prefix", _sys.prefix)
    return measured(
        platform.python_version(),
        "sys.version_info",
        executable=_sys.executable,
        virtualenv=in_venv,
        machine=platform.machine(),
    )


def torch_stack(importer: Importer = _import) -> Reading:
    try:
        torch = importer("torch")
    except Exception as exc:  # ImportError, or a broken wheel raising anything
        return unknown("import torch", f"{type(exc).__name__}: {exc}")
    version = getattr(torch, "__version__", "?")
    cuda_build = getattr(getattr(torch, "version", None), "cuda", None)
    try:
        available = bool(torch.cuda.is_available())
    except Exception:
        available = False
    findings = []
    if cuda_build is None:
        findings.append("CPU-only wheel: this build was compiled without CUDA")
    elif not available:
        findings.append("CUDA build, but no device is visible")
    device = torch.cuda.get_device_name(0) if available else None
    return measured(version, "torch.__version__", cuda_build=cuda_build, cuda_available=available, device=device, findings=findings)


def cuda_toolkit(sys: System) -> Reading:
    text = sys.read("usr/local/cuda/version.json")
    if text:
        try:
            ver = json.loads(text)["cuda"]["version"]
            return measured(ver, "usr/local/cuda/version.json")
        except (KeyError, ValueError):
            pass
    out = sys.run(["nvcc", "--version"])
    if out:
        m = re.search(r"release ([\d.]+)", out)
        if m:
            return measured(m.group(1), "nvcc --version")
    return unknown("usr/local/cuda/version.json", "no CUDA toolkit manifest and no nvcc on PATH")


def opencv_build(importer: Importer = _import) -> Reading:
    try:
        cv2 = importer("cv2")
    except Exception as exc:
        return unknown("import cv2", f"{type(exc).__name__}: {exc}")
    info = cv2.getBuildInformation() if hasattr(cv2, "getBuildInformation") else ""
    gst = re.search(r"GStreamer:\s+(\S+)", info)
    cuda = re.search(r"NVIDIA CUDA:\s+(\S+)", info)
    return measured(
        cv2.__version__,
        "cv2.__version__",
        gstreamer=gst.group(1) if gst else None,
        cuda=cuda.group(1) if cuda else None,
    )


def tensorrt_bindings(importer: Importer = _import) -> Reading:
    try:
        trt = importer("tensorrt")
    except Exception as exc:
        hint = ""
        if _sys.prefix != getattr(_sys, "base_prefix", _sys.prefix):
            hint = " (inside a virtualenv: recreate it with --system-site-packages to see the JetPack bindings)"
        return unknown("import tensorrt", f"{type(exc).__name__}: {exc}{hint}")
    return measured(getattr(trt, "__version__", "?"), "tensorrt.__version__")


def l4t_release(sys: System) -> Reading:
    text = sys.read("etc/nv_tegra_release")
    if not text:
        return unknown("etc/nv_tegra_release", "not a Jetson L4T image")
    m = re.search(r"R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)", text)
    if not m:
        return unknown("etc/nv_tegra_release", "unrecognized format")
    return measured(f"{m.group(1)}.{m.group(2)}", "etc/nv_tegra_release")


def check_against_lock(found: dict[str, Reading], lock: dict[str, str]) -> list[dict[str, Any]]:
    """Compare found versions with an expected-stack lock (prefix match, e.g. "2.5" matches "2.5.0a0+nv")."""
    rows = []
    for key, expected in lock.items():
        r = found.get(key)
        value = None if r is None or not r.known else str(r.value)
        rows.append(
            {
                "component": key,
                "expected": expected,
                "found": value,
                "ok": value is not None and value.startswith(expected),
            }
        )
    return rows


def software_report(sys: System | None = None, importer: Importer = _import, lock: dict[str, str] | None = None) -> dict[str, Any]:
    sys = sys or System()
    found = {
        "python": python_runtime(),
        "torch": torch_stack(importer),
        "cuda": cuda_toolkit(sys),
        "opencv": opencv_build(importer),
        "tensorrt": tensorrt_bindings(importer),
        "l4t": l4t_release(sys),
    }
    report: dict[str, Any] = dict(found)
    if lock:
        report["lock"] = check_against_lock(found, lock)
    return report
