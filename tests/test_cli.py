import json

import pytest

from orinscope.cli import main


@pytest.mark.parametrize(
    "args", [["cost"], ["prune"], ["quantize"], ["distill"], ["agree"], ["events"], ["sync"], ["board"], ["telemetry"]]
)
def test_commands_print_json(args, capsys):
    assert main(args) == 0
    json.loads(capsys.readouterr().out)


def test_sync_on_recorded_session(root, tmp_path, capsys):
    out = tmp_path / "sync.json"
    assert main(["sync", "--session", str(root / "data/measurements/av_sync_session.json"), "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["skew"]["pairs"] == 20 and rep["window_measured_half_width_ms"] > 0


def test_bench_on_saved_samples(tmp_path, capsys):
    p = tmp_path / "s.json"
    p.write_text(json.dumps([400.0] + [18.7] * 49))
    assert main(["bench", "--samples", str(p)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["analysis"]["warmup"]["value"] == 1


def test_errors_exit_nonzero(capsys):
    assert main(["wav", "/no/such/file.wav"]) == 2
