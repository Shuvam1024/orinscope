"""Face detection with the 1 MB RFB-320 detector on ONNX Runtime.

The model scores 4,420 prior boxes on a 320x240 input and returns
corner-form boxes normalized to [0, 1]. Non-maximum suppression collapses the
overlapping detections to one box per face.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "version-RFB-320.onnx"
INPUT_W, INPUT_H = 320, 240


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in image pixels
    score: float


def preprocess(rgb: np.ndarray) -> np.ndarray:
    from PIL import Image

    small = np.asarray(Image.fromarray(rgb).resize((INPUT_W, INPUT_H), Image.BILINEAR), dtype=np.float32)
    x = (small - 127.0) / 128.0
    return x.transpose(2, 0, 1)[None]


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
    return inter / np.maximum(area(box) + area(others) - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.3, max_candidates: int = 200) -> list[int]:
    """Greedy NMS: keep the best box, drop everything overlapping it, repeat."""
    order = np.argsort(-scores)[:max_candidates]
    keep: list[int] = []
    while order.size:
        best = int(order[0])
        keep.append(best)
        rest = order[1:]
        order = rest[iou(boxes[best], boxes[rest]) <= iou_threshold]
    return keep


def decode(
    scores: np.ndarray, boxes: np.ndarray, width: int, height: int, threshold: float = 0.7, iou_threshold: float = 0.3
) -> list[Face]:
    face_p = scores.reshape(-1, 2)[:, 1]
    b = boxes.reshape(-1, 4)
    mask = face_p > threshold
    b, face_p = b[mask], face_p[mask]
    faces = []
    for i in nms(b, face_p, iou_threshold):
        x1, y1, x2, y2 = b[i] * np.array([width, height, width, height])
        faces.append(Face((int(max(x1, 0)), int(max(y1, 0)), int(min(x2, width)), int(min(y2, height))), float(face_p[i])))
    return faces


class FaceDetector:
    def __init__(self, model: str | Path = DEFAULT_MODEL, threshold: float = 0.7):
        import onnxruntime as ort

        if not Path(model).exists():
            raise FileNotFoundError(f"{model} not found; run scripts/fetch_models.sh")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # the published export lists initializers as inputs, which only triggers warnings
        self.session = ort.InferenceSession(str(model), sess_options=opts, providers=ort.get_available_providers())
        self.input = self.session.get_inputs()[0].name
        self.threshold = threshold

    def detect(self, rgb: np.ndarray) -> list[Face]:
        scores, boxes = self.session.run(None, {self.input: preprocess(rgb)})
        return decode(scores, boxes, rgb.shape[1], rgb.shape[0], self.threshold)


def draw(rgb: np.ndarray, faces: list[Face], color=(37, 99, 235), width: int = 3) -> np.ndarray:
    from PIL import Image, ImageDraw

    im = Image.fromarray(rgb.copy())
    d = ImageDraw.Draw(im)
    for f in faces:
        d.rectangle(f.box, outline=color, width=width)
        d.text((f.box[0], max(f.box[1] - 12, 0)), f"{f.score:.2f}", fill=color)
    return np.asarray(im)
