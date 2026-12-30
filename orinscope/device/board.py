"""Hardware identity: module, memory, storage, PCIe, thermals, and power mode."""

from __future__ import annotations

import re
from typing import Any

from orinscope.core.provenance import Reading, measured, unknown
from orinscope.device.system import System

# PCIe transfer rate (GT/s) to generation.
PCIE_GENERATIONS = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}


def module_model(sys: System) -> Reading:
    for rel in ("proc/device-tree/model", "sys/firmware/devicetree/base/model"):
        text = sys.read(rel)
        if text:
            return measured(text, rel)
    return unknown("proc/device-tree/model", "no device-tree model (not a Jetson, or not readable)")


def memory_total(sys: System) -> Reading:
    text = sys.read("proc/meminfo")
    if text is None:
        return unknown("proc/meminfo", "not readable")
    m = re.search(r"^MemTotal:\s+(\d+)\s*kB", text, re.MULTILINE)
    if not m:
        return unknown("proc/meminfo", "no MemTotal line")
    kib = int(m.group(1))
    return measured(kib, "proc/meminfo MemTotal", unit="KiB", gib=round(kib / 2**20, 2))


def root_device(sys: System) -> Reading:
    text = sys.read("proc/mounts")
    if text is None:
        return unknown("proc/mounts", "not readable")
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] == "/":
            dev = parts[0]
            kind = "nvme" if "nvme" in dev else "sd card / emmc" if "mmcblk" in dev else "other"
            return measured(dev, "proc/mounts", filesystem=parts[2], medium=kind)
    return unknown("proc/mounts", "no entry mounted on /")


def nvme_present(sys: System) -> Reading:
    devices = [p.name for p in sys.glob("sys/class/nvme/*")]
    return measured(bool(devices), "sys/class/nvme", controllers=devices)


def parse_link(text: str) -> dict[str, Any] | None:
    speed = re.search(r"Speed\s+([\d.]+)GT/s", text)
    width = re.search(r"Width\s+x(\d+)", text)
    if not speed or not width:
        return None
    gts = float(speed.group(1))
    return {"gt_per_s": gts, "generation": PCIE_GENERATIONS.get(gts), "lanes": int(width.group(1))}


def pcie_link(sys: System, lspci_text: str | None = None) -> Reading:
    """Compare what the NVMe link can do (LnkCap) with what it trained to (LnkSta)."""
    text = lspci_text if lspci_text is not None else sys.run(["lspci", "-vv"])
    if text is None:
        return unknown("lspci -vv", "lspci unavailable or needs root")
    blocks = re.split(r"\n(?=\S)", text)
    for block in blocks:
        if not re.search(r"Non-Volatile memory controller", block):
            continue
        cap_line = next((ln for ln in block.splitlines() if "LnkCap:" in ln), "")
        sta_line = next((ln for ln in block.splitlines() if "LnkSta:" in ln), "")
        cap, sta = parse_link(cap_line), parse_link(sta_line)
        if not cap or not sta:
            return unknown("lspci -vv", "NVMe controller found but link fields missing (run as root)")
        degraded = sta["gt_per_s"] < cap["gt_per_s"] or sta["lanes"] < cap["lanes"]
        verdict = f"trained at gen {sta['generation']} x{sta['lanes']} of a possible gen {cap['generation']} x{cap['lanes']}" + (
            " (degraded)" if degraded else ""
        )
        return measured(verdict, "lspci -vv LnkCap/LnkSta", capability=cap, negotiated=sta, degraded=degraded)
    return unknown("lspci -vv", "no NVMe controller on the PCIe bus")


def thermal_zones(sys: System) -> Reading:
    zones: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for zone in sys.glob("sys/class/thermal/thermal_zone*"):
        rel = str(zone.relative_to(sys.root))
        name = sys.read(f"{rel}/type") or zone.name
        raw = sys.read(f"{rel}/temp")
        try:
            millideg = int(raw) if raw is not None else None
        except ValueError:
            millideg = None
        if millideg is None or millideg < -40_000 or millideg > 150_000:
            skipped.append({"zone": name, "raw": str(raw)})
            continue
        zones.append({"zone": name, "celsius": millideg / 1000.0})
    if not zones:
        return unknown("sys/class/thermal", "no decodable thermal zones", skipped=skipped)
    hottest = max(zones, key=lambda z: z["celsius"])
    return measured(hottest["celsius"], "sys/class/thermal/*/temp", hottest=hottest["zone"], zones=zones, skipped=skipped)


def power_mode(sys: System, nvpmodel_text: str | None = None) -> Reading:
    text = nvpmodel_text if nvpmodel_text is not None else sys.run(["nvpmodel", "-q"])
    if text is None:
        return unknown("nvpmodel -q", "nvpmodel not found (not a Jetson?)")
    m = re.search(r"NV Power Mode:\s*(\S+)", text)
    if not m:
        return unknown("nvpmodel -q", "unexpected output")
    index = next((int(t) for t in text.split() if t.isdigit()), None)
    return measured(m.group(1), "nvpmodel -q", mode_index=index)


def board_report(sys: System | None = None) -> dict[str, Reading]:
    sys = sys or System()
    return {
        "module": module_model(sys),
        "memory": memory_total(sys),
        "root_device": root_device(sys),
        "nvme": nvme_present(sys),
        "pcie_link": pcie_link(sys),
        "thermal": thermal_zones(sys),
        "power_mode": power_mode(sys),
    }
