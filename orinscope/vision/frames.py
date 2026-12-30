"""What a camera frame costs on the memory bus, and whether it is worth trusting.

Before a model sees a pixel, the frame has been unpacked from the sensor,
converted, resized and cast, and each step reads and writes DRAM. On a board
where the CPU, GPU and camera share one memory bus, those bytes are the budget.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# bytes per pixel, and a note on where the format shows up
FORMATS: dict[str, tuple[float, str]] = {
    "raw10": (1.25, "CSI wire: four 10-bit pixels packed into five bytes, before the ISP"),
    "gray8": (1.0, "luma only"),
    "nv12": (1.5, "ISP output: full-res Y plane plus half-res interleaved UV"),
    "yuyv": (2.0, "packed 4:2:2, common on USB cameras"),
    "bgr8": (3.0, "OpenCV's default"),
    "bgrx8": (4.0, "BGR padded to 32 bits for aligned GPU access"),
    "rgb_f32": (12.0, "model input after the uint8 -> float32 cast"),
}

BLACK_MAX = 1.0 / 255.0
FLAT_SPREAD = 0.02
DARK_MEAN = 0.10


def frame_bytes(width: int, height: int, fmt: str) -> int:
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; known: {', '.join(FORMATS)}")
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    return int(round(width * height * FORMATS[fmt][0]))


def stream_bandwidth(width: int, height: int, fmt: str, fps: float) -> float:
    return frame_bytes(width, height, fmt) * fps


def step_traffic(src_bytes: float, dst_bytes: float) -> float:
    """A pass over a frame reads the source once and writes the destination once."""
    return src_bytes + dst_bytes


def pipeline_cost(width: int, height: int, model_w: int = 224, model_h: int = 224, fps: float = 30.0) -> dict[str, Any]:
    """Bytes moved by the usual NV12 -> BGR -> resize -> float32 pre-processing chain."""
    nv12, bgr = frame_bytes(width, height, "nv12"), frame_bytes(width, height, "bgr8")
    small = frame_bytes(model_w, model_h, "bgr8")
    steps = [
        {"step": "nv12 -> bgr8", "bytes": step_traffic(nv12, bgr)},
        {"step": f"resize to {model_w}x{model_h}", "bytes": step_traffic(bgr, small)},
        {"step": "cast uint8 -> float32 (full frame)", "bytes": step_traffic(bgr, bgr * 4)},
        {"step": "cast uint8 -> float32 (after resize)", "bytes": step_traffic(small, small * 4)},
    ]
    per_frame = steps[0]["bytes"] + steps[1]["bytes"] + steps[3]["bytes"]
    return {
        "frame": [width, height],
        "formats": [
            {"format": f, "bytes": frame_bytes(width, height, f), "vs_bgr8": FORMATS[f][0] / 3.0, "note": FORMATS[f][1]} for f in FORMATS
        ],
        "steps": steps,
        "resize_first_bytes_per_frame": per_frame,
        "resize_first_bytes_per_s": per_frame * fps,
        "stream_bgr8_bytes_per_s": stream_bandwidth(width, height, "bgr8", fps),
        "stream_nv12_bytes_per_s": stream_bandwidth(width, height, "nv12", fps),
    }


def luma(frame: np.ndarray) -> np.ndarray:
    """Luma in [0, 1] from a gray or BGR uint8 frame (BT.601 weights)."""
    f = frame.astype(np.float32) / 255.0
    if f.ndim == 2:
        return f
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    return 0.114 * b + 0.587 * g + 0.299 * r


def frame_health(frame: np.ndarray) -> dict[str, Any]:
    """Classify a frame as black, flat, dark, or a usable scene.

    Spread is the 1st-to-99th percentile range of luma, so a few hot pixels on
    a covered lens do not make it look structured.
    """
    y = luma(frame)
    p1, p99 = np.percentile(y, [1, 99])
    stats = {"mean": float(y.mean()), "std": float(y.std()), "spread": float(p99 - p1), "max": float(y.max())}
    if stats["max"] <= BLACK_MAX:
        verdict = ("black", "no pixel above 1/255: lens covered or sensor not streaming")
    elif stats["spread"] < FLAT_SPREAD:
        verdict = ("flat", "almost no structure: pointed at a wall, or out of focus")
    elif stats["mean"] < DARK_MEAN:
        verdict = ("dark", "structured but underexposed")
    else:
        verdict = ("scene", "exposed and structured")
    return {"class": verdict[0], "reason": verdict[1], **stats}


def csi_pipeline(sensor_id: int = 0, width: int = 1920, height: int = 1080, fps: int = 30) -> str:
    """GStreamer pipeline for the Jetson CSI camera through the Argus ISP into OpenCV."""
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, framerate={fps}/1, format=NV12 ! "
        "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! "
        "appsink drop=true max-buffers=1"
    )


def capture(pipeline: str | None = None, warmup: int = 15) -> np.ndarray:
    """Grab one frame from the CSI camera, discarding the first frames while auto-exposure settles."""
    import cv2  # only needed on the device

    cap = cv2.VideoCapture(pipeline or csi_pipeline(), cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError("camera pipeline did not open (is the camera overlay enabled in jetson-io?)")
    try:
        frame = None
        for _ in range(warmup + 1):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("camera opened but returned no frame")
        return frame
    finally:
        cap.release()


def frame_report(frame: np.ndarray, fps: float = 30.0) -> dict[str, Any]:
    h, w = frame.shape[:2]
    return {"health": frame_health(frame), "memory": pipeline_cost(w, h, fps=fps)}
