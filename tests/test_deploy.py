import pytest

from orinscope.deploy import agreement


def test_latency_and_speedup():
    lat = agreement.latency([1, 2, 3, 4, 100])
    assert lat["p50"] == 3 and lat["worst"] == 100 and lat["jitter"] == pytest.approx(lat["p95"] - 3)
    s = agreement.speedup(0.08, 0.02)
    assert s["factor"] == 4 and s["saved_ms"] == pytest.approx(0.06)
    with pytest.raises(ValueError):
        agreement.latency([1.0, -1.0])
    with pytest.raises(ValueError):
        agreement.latency([True, 1.0])


def test_relative_error_uses_floor():
    d = agreement.deviation([0.0, 1.0], [1e-4, 1.0])
    assert d["max_rel"] == pytest.approx(0.1)  # 1e-4 / 1e-3 floor, not infinity


def test_margin_certificate():
    rows = [[3.0, 1.0], [1.0, 1.05]]
    assert agreement.margin_certificate(rows, 0.01)["rows_at_risk"] == []  # gap 0.05 > 2 * 0.01
    assert agreement.margin_certificate(rows, 0.03)["rows_at_risk"] == [1]  # gap 0.05 <= 2 * 0.03
    assert agreement.margin_certificate([[3.0, 1.0]], 0.5)["certified"]


def test_example_document(root):
    import json

    rep = agreement.compare(json.loads((root / "configs/examples/agreement.json").read_text()))
    assert rep["speedup_p50"]["faster"]
    assert rep["top1"]["rate"] == 1.0
