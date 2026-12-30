import numpy as np
import pytest

from orinscope.audio import events, sync, wav


def tone(seconds=1.0, rate=16000, peak=0.05):
    t = np.arange(int(seconds * rate)) / rate
    return peak * np.sin(2 * np.pi * 440 * t)


def test_wav_round_trip_and_levels(tmp_path):
    p = wav.write_wav(tmp_path / "a.wav", tone(), 16000)
    rep = wav.analyze(p, {"sample_rate": 16000, "channels": 1, "bit_depth": 16})
    assert rep["geometry"]["ok"] and rep["geometry"]["frames"] == 16000
    lv = rep["levels"]
    assert lv["peak_dbfs"] == pytest.approx(20 * np.log10(0.05), abs=0.01)
    assert lv["bits_in_use"] == pytest.approx(16 + lv["peak_dbfs"] / wav.DB_PER_BIT)
    assert lv["crest_db"] == pytest.approx(3.01, abs=0.05)  # a sine wave
    assert lv["usable"]


def test_wav_mismatch_and_truncation(tmp_path):
    p = wav.write_wav(tmp_path / "a.wav", tone(), 16000)
    data = p.read_bytes()
    (tmp_path / "cut.wav").write_bytes(data[:-1])
    rep = wav.analyze(tmp_path / "cut.wav", {"sample_rate": 44100})
    g = rep["geometry"]
    assert g["truncated"] and not g["whole_frames"] and g["mismatches"][0]["field"] == "sample_rate"


def test_clipping_is_too_hot():
    x = np.clip(tone(peak=2.0), -1, 1).reshape(-1, 1)
    assert "too hot" in wav.levels(x, 16)["issues"]


def test_record_audit():
    a = wav.record_audit({"sample_rate": 16000, "channels": 1, "bit_depth": 16, "mic_distance_cm": 30, "operator_notes": ""})
    assert "mic_distance_cm" in a["present"] and "operator_notes" in a["blank"] and not a["complete"]


def test_plan_validation():
    good = {"window_ms": 500, "hop_ms": 100, "enter": 0.6, "leave": 0.4, "k": 2, "n": 3, "refractory_ms": 300}
    assert events.validate_plan(good) == []
    assert events.decision_latency_ms(good) == 600
    bad = {**good, "hop_ms": 600, "leave": 0.7, "k": 4}
    assert len(events.validate_plan(bad)) == 3


def test_rates_return_none_on_empty_denominators():
    r = events.rates(events.confusion([0.1, 0.2], [False, False], 0.5))
    assert r["recall"] is None and r["precision"] is None and r["false_positive_rate"] == 0


def test_rare_events_crush_precision():
    p = events.precision_in_deployment(recall=0.95, fpr=0.01, events_per_hour=10, decisions_per_hour=36000)
    assert p["precision"] < 0.05


def test_smoothing_chain_and_matching():
    plan = {"window_ms": 500, "hop_ms": 100, "enter": 0.6, "leave": 0.4, "k": 2, "n": 3, "refractory_ms": 300}
    scores = [0.1, 0.7, 0.8, 0.5, 0.45, 0.3, 0.1, 0.9, 0.2, 0.9, 0.95, 0.1, 0.1]
    onsets = events.detect(scores, plan)
    assert onsets == [0.2, 0.9]
    m = events.match(onsets, [0.15, 0.95, 2.0], collar_s=0.1)
    assert m["hits"] == 2 and m["misses"] == 1 and m["false_alarms"] == 0


def test_quantization_floor_and_coverage():
    f = sync.quantization_floor(100, 100 / 3)
    assert f["worst_case_ms"] == pytest.approx(66.667, abs=1e-3)
    assert f["rms_ms"] == pytest.approx(30.43, abs=0.01)
    assert f["dominant"] == "hop" and f["dominant_share_of_variance"] == pytest.approx(0.9)
    a, b = 100 / 3, 100
    assert sync.coverage(0, b, a) == 0
    assert sync.coverage((b - a) / 2, b, a) == pytest.approx(1 - a / b)
    assert sync.coverage((a + b) / 2, b, a) == 1
    w = sync.window_for(0.95, b, a)
    assert sync.coverage(w["grid_half_width_ms"], b, a) == pytest.approx(0.95)


def test_stamps_and_drift():
    s = sync.stamp_split(1.0, 1.0333, 1.0365)
    assert s["driver_ms"] == pytest.approx(33.3) and s["code_ms"] == pytest.approx(3.2)
    with pytest.raises(ValueError):
        sync.stamp_split(2.0, 1.0, 3.0)
    d = sync.sample_clock_drift(441000, 44100, 9.995)
    assert d["ppm"] == pytest.approx(500.25, abs=0.01)


def test_skew_from_recorded_session(root):
    import json

    s = json.loads((root / "data/measurements/av_sync_session.json").read_text())
    est = sync.estimate_skew(s["audio_decided_s"], s["vision_decided_s"])
    assert est["pairs"] == 20
    assert 0.6 < est["skew_s"] < 0.75
