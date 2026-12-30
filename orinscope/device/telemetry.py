"""Device state that changes during a run: clocks, load, power rails."""

from __future__ import annotations

from typing import Any

from orinscope.core.provenance import Reading, measured, unknown
from orinscope.device.board import power_mode, thermal_zones
from orinscope.device.system import System

GPU_LOAD_PATHS = ("sys/devices/platform/gpu.0/load", "sys/devices/gpu.0/load")
CPUFREQ = "sys/devices/system/cpu/cpu0/cpufreq"


def gpu_load(sys: System) -> Reading:
    for rel in GPU_LOAD_PATHS:
        raw = sys.read(rel)
        if raw and raw.isdigit():
            return measured(int(raw) / 10.0, rel, unit="percent")
    return unknown(GPU_LOAD_PATHS[0], "no GPU load node")


def cpu_clocks(sys: System) -> Reading:
    """Whether the CPU governor is pinned (jetson_clocks sets min == max)."""
    lo, hi, cur = (sys.read(f"{CPUFREQ}/{n}") for n in ("scaling_min_freq", "scaling_max_freq", "scaling_cur_freq"))
    if not (lo and hi and lo.isdigit() and hi.isdigit()):
        return unknown(CPUFREQ, "cpufreq not readable")
    return measured(
        int(lo) == int(hi),
        f"{CPUFREQ}/scaling_min_freq vs scaling_max_freq",
        min_khz=int(lo),
        max_khz=int(hi),
        cur_khz=int(cur) if cur and cur.isdigit() else None,
        meaning="pinned (jetson_clocks)" if int(lo) == int(hi) else "governor free to scale",
    )


def power_rails(sys: System) -> Reading:
    """Read INA3221 rails exposed through hwmon (millivolts and milliamps)."""
    rails = []
    for hw in sys.glob("sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*"):
        rel = str(hw.relative_to(sys.root))
        for ch in (1, 2, 3):
            label = sys.read(f"{rel}/in{ch}_label")
            mv, ma = sys.read(f"{rel}/in{ch}_input"), sys.read(f"{rel}/curr{ch}_input")
            if label and mv and ma and mv.isdigit() and ma.isdigit():
                rails.append({"rail": label, "mV": int(mv), "mA": int(ma), "mW": int(mv) * int(ma) / 1000.0})
    if not rails:
        return unknown("sys/bus/i2c/drivers/ina3221", "no INA3221 hwmon rails")
    return measured(sum(r["mW"] for r in rails), "ina3221 hwmon", unit="mW", rails=rails)


def snapshot(sys: System | None = None) -> dict[str, Any]:
    sys = sys or System()
    return {
        "power_mode": power_mode(sys),
        "cpu_clocks": cpu_clocks(sys),
        "gpu_load": gpu_load(sys),
        "thermal": thermal_zones(sys),
        "power": power_rails(sys),
    }
