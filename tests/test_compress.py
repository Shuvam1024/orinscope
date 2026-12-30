import numpy as np
import pytest

from orinscope.compress import distill, prune, quantize, weights


@pytest.fixture
def ws(root):
    return weights.load(root / "configs/models/tinyconv.json")


def test_fixture_is_reproducible(ws, root):
    again = weights.load(root / "configs/models/tinyconv.json")
    assert all(np.array_equal(a, b) for a, b in zip(ws.tensors.values(), again.tensors.values()))
    assert ws.params == 16 * 27 + 32 * 16 * 9 + 64 * 32 * 9 + 640


def test_mask_zeroes_but_does_not_shrink(ws):
    masked, _ = prune.prune_unstructured(ws, 0.75)
    assert masked.params == ws.params
    assert prune.storage_bytes(masked, "dense") == prune.storage_bytes(ws, "dense")
    assert prune.storage_bytes(masked, "masked") > prune.storage_bytes(ws, "dense")
    zeros = sum(int((w == 0).sum()) for w in masked.tensors.values())
    assert abs(zeros / ws.params - 0.75) < 0.01


def test_channel_removal_shrinks_and_propagates(ws):
    small = prune.prune_channels(ws, 0.5)
    shapes = {k: v.shape for k, v in small.tensors.items()}
    assert shapes["conv1.weight"] == (8, 3, 3, 3)
    assert shapes["conv2.weight"] == (16, 8, 3, 3)
    assert shapes["conv3.weight"] == (32, 16, 3, 3)
    assert shapes["fc.weight"] == (10, 32)  # classes are protected, inputs follow conv3
    assert small.params < 0.3 * ws.params


def test_channel_keep_prefers_large_norms():
    w = np.zeros((4, 2), dtype=np.float32)
    w[1], w[3] = 5, 1
    assert list(prune.channels_to_keep(w, 0.5)) == [1, 3]


def test_quantization_errors_are_ordered(ws):
    acts = weights.generate_activations(64, seed=0)
    fp16 = quantize.evaluate(ws, acts, quantize.QuantConfig("fp16"))
    pt = quantize.evaluate(ws, acts, quantize.QuantConfig("int8", "per_tensor"))
    pc = quantize.evaluate(ws, acts, quantize.QuantConfig("int8", "per_channel"))
    assert fp16["weight_rel_error"] < pc["weight_rel_error"] < pt["weight_rel_error"]
    assert pc["bytes"] > pt["bytes"]  # per-channel pays for its scales


def test_narrow_calibration_clips_activations(ws):
    acts = weights.generate_activations(64, seed=0)
    good = quantize.evaluate(ws, acts, quantize.QuantConfig(calibration="all"))
    bad = quantize.evaluate(ws, acts, quantize.QuantConfig(calibration="narrowest_class"))
    assert good["bytes"] == bad["bytes"]
    assert good["activations_clipped"] == 0
    assert bad["activations_clipped"] > 0.2
    assert bad["activation_rel_error"] > 10 * good["activation_rel_error"]


def test_pareto_front():
    rows = [
        {"bits_per_weight": 8, "weight_rel_error": 0.01, "config": "a"},
        {"bits_per_weight": 8, "weight_rel_error": 0.02, "config": "b"},
        {"bits_per_weight": 32, "weight_rel_error": 0.0, "config": "c"},
    ]
    assert [r["config"] for r in quantize.pareto_front(rows, ("bits_per_weight", "weight_rel_error"))] == ["a", "c"]


def test_temperature_reveals_wrong_classes():
    table = distill.temperature_table([6.0, 2.5, 1.0, -1.0], [1, 4])
    assert table[1]["wrong_class_mass"] > table[0]["wrong_class_mass"]
    assert table[1]["entropy_bits"] > table[0]["entropy_bits"]


def test_t2_scaling_and_blend_share():
    t, s = [6.0, 2.5, 1.0], [3.0, 1.5, 1.2]
    scaled, raw = distill.loss_terms(t, s, 0, 4.0), distill.loss_terms(t, s, 0, 4.0, scale_t2=False)
    assert scaled["soft"] == pytest.approx(16 * raw["soft"])
    share = distill.blend_share(0.5, soft=3.0, hard=1.0)
    assert share["soft_share"] == pytest.approx(0.75)
    assert distill.blend_share(share["alpha_for_even_split"], 3.0, 1.0)["soft_share"] == pytest.approx(0.5)


def test_ledger_diagnoses_teacher_in_graph():
    r = distill.reconcile(measured_ratio=3.0, student_fwd_flops=1.0, teacher_fwd_flops=2.0)
    assert r["predicted_no_grad"] == pytest.approx(5 / 3)
    assert r["predicted_in_graph"] == pytest.approx(3.0)
    assert "autograd" in r["diagnosis"]


def test_gain_survival():
    assert distill.gain_report(71.2, 70.0, int8_drop_distilled=2.0, int8_drop_plain=0.5)["survives_int8"] == "fail"
    assert distill.gain_report(71.2, 70.0)["survives_int8"] == "unknown"
    assert distill.gain_report(71.2, 70.0, 1.5)["gain_per_extra_compute"] == pytest.approx(2.4)
    assert [r["survives"] for r in distill.breakeven(1.2, [0.0, 1.2, 2.0])] == [True, False, False]
