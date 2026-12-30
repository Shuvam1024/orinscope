from types import SimpleNamespace

from orinscope.device import board, software, telemetry
from orinscope.device.system import System

LSPCI = """0004:01:00.0 Non-Volatile memory controller: Some NVMe SSD
\tLnkCap:\tPort #0, Speed 16GT/s, Width x4, ASPM L1
\tLnkSta:\tSpeed 8GT/s, Width x4
0001:00:00.0 PCI bridge: NVIDIA Corporation Device 229e
"""

NVPMODEL = "NV Power Mode: 25W\n1\n"


def no_commands(argv):
    return None


def test_board_on_fake_jetson(fake_jetson):
    sys = System(fake_jetson, no_commands)
    assert board.module_model(sys).value.startswith("NVIDIA Jetson Orin Nano")
    mem = board.memory_total(sys)
    assert mem.value == 7802784 and mem.detail["gib"] == 7.44
    root = board.root_device(sys)
    assert root.value == "/dev/nvme0n1p1" and root.detail["medium"] == "nvme"
    assert board.nvme_present(sys).value is True
    thermal = board.thermal_zones(sys)
    assert thermal.value == 47.25 and thermal.detail["hottest"] == "cpu-thermal"
    assert [s["zone"] for s in thermal.detail["skipped"]] == ["tj-thermal"]


def test_pcie_link_flags_degraded_training(fake_jetson):
    r = board.pcie_link(System(fake_jetson, no_commands), LSPCI)
    assert r.known and r.detail["degraded"] is True
    assert r.detail["capability"]["generation"] == 4 and r.detail["negotiated"]["generation"] == 3


def test_missing_reads_are_explicit_unknowns(tmp_path):
    sys = System(tmp_path, no_commands)
    report = board.board_report(sys)
    unknown = {k for k, v in report.items() if not v.known}
    assert {"module", "memory", "root_device", "pcie_link", "thermal", "power_mode"} <= unknown
    assert all(report[k].reason for k in unknown)


def test_power_mode_parsing(fake_jetson):
    r = board.power_mode(System(fake_jetson, no_commands), NVPMODEL)
    assert r.value == "25W" and r.detail["mode_index"] == 1


def test_software_probes(fake_jetson):
    sys = System(fake_jetson, no_commands)
    assert software.l4t_release(sys).value == "36.4.3"
    assert software.cuda_toolkit(sys).value == "12.6.68"


def fake_importer(modules):
    def imp(name):
        if name in modules:
            return modules[name]
        raise ImportError(f"No module named {name!r}")

    return imp


def test_cpu_only_torch_wheel_is_a_finding():
    torch = SimpleNamespace(__version__="2.5.0", version=SimpleNamespace(cuda=None), cuda=SimpleNamespace(is_available=lambda: False))
    r = software.torch_stack(fake_importer({"torch": torch}))
    assert r.known and r.detail["cuda_available"] is False
    assert "CPU-only" in r.detail["findings"][0]


def test_lock_check(fake_jetson):
    torch = SimpleNamespace(
        __version__="2.5.0a0+872d972e41.nv24.08",
        version=SimpleNamespace(cuda="12.6"),
        cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "Orin"),
    )
    rep = software.software_report(
        System(fake_jetson, no_commands), fake_importer({"torch": torch}), {"torch": "2.5.0", "l4t": "36.4", "tensorrt": "10.3"}
    )
    rows = {r["component"]: r for r in rep["lock"]}
    assert rows["torch"]["ok"] and rows["l4t"]["ok"]
    assert rows["tensorrt"]["ok"] is False and rows["tensorrt"]["found"] is None


def test_cpu_clock_pinning(fake_jetson):
    r = telemetry.cpu_clocks(System(fake_jetson, no_commands))
    assert r.value is False and r.detail["max_khz"] == 1510400
