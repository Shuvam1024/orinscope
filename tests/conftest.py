from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def root() -> Path:
    return ROOT


@pytest.fixture
def fake_jetson(tmp_path: Path) -> Path:
    """A minimal fake Jetson filesystem."""
    (tmp_path / "proc/device-tree").mkdir(parents=True)
    (tmp_path / "proc/device-tree/model").write_text("NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super\x00")
    (tmp_path / "proc/meminfo").write_text("MemTotal:        7802784 kB\nMemFree: 1 kB\n")
    (tmp_path / "proc/mounts").write_text("/dev/nvme0n1p1 / ext4 rw 0 0\ntmpfs /run tmpfs rw 0 0\n")
    (tmp_path / "sys/class/nvme/nvme0").mkdir(parents=True)
    for i, (name, temp) in enumerate([("cpu-thermal", "47250"), ("gpu-thermal", "46000"), ("tj-thermal", "-256000")]):
        z = tmp_path / f"sys/class/thermal/thermal_zone{i}"
        z.mkdir(parents=True)
        (z / "type").write_text(name)
        (z / "temp").write_text(temp)
    cf = tmp_path / "sys/devices/system/cpu/cpu0/cpufreq"
    cf.mkdir(parents=True)
    (cf / "scaling_min_freq").write_text("729600")
    (cf / "scaling_max_freq").write_text("1510400")
    (cf / "scaling_cur_freq").write_text("1510400")
    (tmp_path / "etc").mkdir()
    (tmp_path / "etc/nv_tegra_release").write_text("# R36 (release), REVISION: 4.3, GCID: 1, BOARD: generic, EABI: aarch64\n")
    (tmp_path / "usr/local/cuda").mkdir(parents=True)
    (tmp_path / "usr/local/cuda/version.json").write_text('{"cuda": {"name": "CUDA SDK", "version": "12.6.68"}}')
    return tmp_path
