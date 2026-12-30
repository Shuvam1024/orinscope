import numpy as np
import pytest

from orinscope.vision import edges, faces, frames, threshold


def test_frame_bytes_and_fp32_cast():
    assert frames.frame_bytes(1920, 1080, "nv12") == 3_110_400
    assert frames.frame_bytes(1920, 1080, "raw10") == 2_592_000
    cost = frames.pipeline_cost(1920, 1080)
    cast = next(s for s in cost["steps"] if s["step"].startswith("cast uint8 -> float32 (full"))
    assert cast["bytes"] == 6_220_800 * 5  # read 1 byte, write 4, per element
    with pytest.raises(ValueError):
        frames.frame_bytes(1920, 1080, "mjpeg")


def test_frame_health_classes():
    rng = np.random.default_rng(0)
    assert frames.frame_health(np.zeros((40, 40, 3), np.uint8))["class"] == "black"
    assert frames.frame_health(np.full((40, 40, 3), 128, np.uint8))["class"] == "flat"
    assert frames.frame_health(rng.integers(0, 20, (40, 40, 3), dtype=np.uint8))["class"] == "dark"
    assert frames.frame_health(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8))["class"] == "scene"


def test_canny_finds_a_square_outline():
    img = np.zeros((64, 64), np.float32)
    img[16:48, 16:48] = 255
    e = edges.canny(img)
    assert e[16:48, 14:19].any() and not e[28:36, 28:36].any() and not e[:8, :8].any()


def test_hysteresis_keeps_weak_edges_touching_strong():
    t = np.zeros((5, 7))
    t[2, 1:6] = [80, 30, 30, 30, 0]
    t[0, 6] = 30  # isolated weak pixel
    keep = edges.hysteresis(t, 20, 60)
    assert keep[2, 1:5].all() and not keep[0, 6]


def test_otsu_splits_bimodal_image():
    img = np.concatenate([np.full(500, 40), np.full(500, 200)]).reshape(25, 40)
    t = threshold.otsu_threshold(img)
    assert 40 <= t < 200
    mask, _ = threshold.binarize(img)
    assert mask.mean() == 0.5


def test_clean_removes_specks():
    m = np.zeros((30, 30), bool)
    m[5:20, 5:20] = True
    m[25, 25] = True
    out = threshold.clean(m, min_area=10)
    assert not out[25, 25] and out[10, 10]


def test_nms_and_decode():
    boxes = np.array([[0.1, 0.1, 0.5, 0.5], [0.12, 0.1, 0.52, 0.5], [0.6, 0.6, 0.9, 0.9]], np.float32)
    scores = np.array([[0.1, 0.9], [0.2, 0.8], [0.05, 0.95]], np.float32)
    found = faces.decode(scores[None], boxes[None], 320, 240)
    assert len(found) == 2 and found[0].score == pytest.approx(0.95)


def test_detector_runs_on_cpu():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("PIL")
    det = faces.FaceDetector()
    rgb = np.full((240, 320, 3), 90, np.uint8)
    assert det.detect(rgb) == []  # a blank frame has no faces
    scores, boxes = det.session.run(None, {det.input: faces.preprocess(rgb)})
    assert scores.shape == (1, 4420, 2) and boxes.shape == (1, 4420, 4)
