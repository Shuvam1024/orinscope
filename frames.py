"""What a camera frame costs on the memory bus before a network sees it.

A 1920x1080 frame is 3.1 MB in NV12, the ISP's output, and 6.2 MB in the BGR
most code converts it to. Every conversion, resize, and float cast reads one
buffer and writes another. This prices each step, classifies whether the frame
holds a usable scene at all, and writes both to a JSON report.

Run with an image path to price a file, or with none to capture one frame from
the CSI camera.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np


class FrameError(ValueError):
    """A shape, format, or frame this module cannot price."""


FORMATS: tuple[str, ...] = ("raw10", "gray8", "nv12", "i420", "rgb", "bgr",
                            "bgrx")

FORMAT_NOTES: dict[str, str] = {
    "raw10": "on the CSI wire, four pixels packed into five bytes, no ISP yet",
    "gray8": "luma only, which is a decision about colour and not a format",
    "nv12": "luma full, chroma quartered and interleaved -- the ISP's output",
    "i420": "the same bytes as NV12 with the two chroma planes kept apart",
    "rgb": "three bytes, nothing shared, nothing wasted",
    "bgr": "the same three bytes, ordered the way OpenCV expects them",
    "bgrx": "four bytes, one of which nobody reads, bought for alignment",
}

# A frame is black when nothing in it is above one part in 255, the smallest
# step an 8-bit frame can show. A dark room still has a maximum well above it.
BLACK_MAX = 1.0 / 255.0

# Signal but no structure: a uniform grey frame, or a sensor stuck in a test
# pattern.
FLAT_SPREAD = 0.02

# Structure present, but too little light to trust it.
DARK_MEAN = 0.10


def _bytes_per_pixel(fmt: str) -> float:
    table = {
        # Full-resolution luma plus half-width, half-height chroma: 1 + 1/4 +
        # 1/4. NV12 and I420 lay the chroma out differently and cost the same.
        "nv12": 1.5,
        "i420": 1.5,
        # Ten bits per pixel on the wire, four pixels in five bytes.
        "raw10": 1.25,
        "gray8": 1.0,
        "rgb": 3.0,
        "bgr": 3.0,
        # The fourth byte is padding and costs as much to move as the rest.
        "bgrx": 4.0,
    }
    key = str(fmt).lower()
    if key not in table:
        raise FrameError(f"format {fmt!r} is not one of {', '.join(FORMATS)}")
    return table[key]


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------

def gstreamer_pipeline(
    capture_width: int = 1920,
    capture_height: int = 1080,
    display_width: int = 1920,
    display_height: int = 1080,
    framerate: int = 30,
    flip_method: int = 0,
) -> str:
    return (
        f"nvarguscamerasrc ! "
        f"video/x-raw(memory:NVMM), width=(int){capture_width}, height=(int){capture_height}, "
        f"format=(string)NV12, framerate=(fraction){framerate}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){display_width}, height=(int){display_height}, format=(string)BGRx ! "
        f"videoconvert ! "
        f"video/x-raw, format=(string)BGR ! "
        f"appsink drop=1"
    )


def grab_frame(pipeline: str, warmup_frames: int = 15) -> np.ndarray:
    """One frame, after letting auto-exposure and white balance settle."""
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError("Failed to open camera via GStreamer pipeline.")
    try:
        for _ in range(warmup_frames):
            ret, _ = cap.read()
            if not ret:
                time.sleep(0.03)
        ret, frame = cap.read()
        if not ret or frame is None:
            raise RuntimeError("Camera opened, but failed to capture a valid frame.")
        return frame
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Pricing and classification
# ---------------------------------------------------------------------------

def frame_bytes(width: int, height: int, fmt: str) -> int:
    for name, v in (("width", width), ("height", height)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v <= 0:
            raise FrameError(f"{name} must be a positive integer, got {v!r}")
    bpp = _bytes_per_pixel(str(fmt).lower())
    return int(math.ceil(int(width) * int(height) * bpp))


def bytes_per_second(width: int, height: int, fmt: str, fps: float) -> float:
    if fps <= 0:
        raise FrameError(f"fps must be positive, got {fps!r}")
    return float(frame_bytes(width, height, fmt) * fps)


def frame_stats(pixels: Sequence[float] | Iterable[float]) -> dict[str, float]:
    values = [float(v) for v in pixels]
    if not values:
        raise FrameError("no pixel values: a failed read is not a black frame")
    vmin = min(values)
    vmax = max(values)
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return {
        "min": vmin,
        "max": vmax,
        "mean": mean,
        "spread": vmax - vmin,
        "sd": math.sqrt(var),
        "samples": float(n),
    }


def classify(stats: dict[str, float]) -> tuple[str, str]:
    missing = [k for k in ("max", "spread", "mean") if k not in stats]
    if missing:
        raise FrameError(f"stats is missing {missing}")
    vmax, spread, mean = stats["max"], stats["spread"], stats["mean"]
    if vmax <= BLACK_MAX:
        return "black", f"max {vmax:.4f} <= {BLACK_MAX:.4f}. No light reached the sensor."
    if spread < FLAT_SPREAD:
        return "flat", f"spread {spread:.4f} < {FLAT_SPREAD}. No structure across the frame."
    if mean < DARK_MEAN:
        return "dark", f"mean {mean:.4f} < {DARK_MEAN}. Structured but underexposed."
    return "scene", f"mean {mean:.4f}, spread {spread:.4f}. Exposed and structured."


def conversion_bytes(width: int, height: int, src: str, dst: str) -> int:
    if str(src).lower() == str(dst).lower():
        return 0
    return frame_bytes(width, height, src) + frame_bytes(width, height, dst)


def resize_bytes(src_w: int, src_h: int, dst_w: int, dst_h: int,
                 fmt: str) -> int:
    return frame_bytes(src_w, src_h, fmt) + frame_bytes(dst_w, dst_h, fmt)


def normalise_bytes(width: int, height: int, channels: int = 3,
                    out_bytes: int = 4) -> int:
    if width <= 0 or height <= 0 or channels <= 0:
        raise FrameError(
            f"width, height and channels must be positive, got "
            f"{width}, {height}, {channels}"
        )
    p = int(width) * int(height) * int(channels)
    return p * 1 + p * int(out_bytes)


def summarise_formats(width: int, height: int) -> list[dict[str, Any]]:
    base = frame_bytes(width, height, "rgb")
    rows: list[dict[str, Any]] = []
    for fmt in FORMATS:
        n = frame_bytes(width, height, fmt)
        rows.append({
            "format": fmt,
            "bytes_per_pixel": _bytes_per_pixel(fmt),
            "bytes": n,
            "relative_to_rgb": n / base,
            "note": FORMAT_NOTES[fmt],
        })
    return rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def frame_report(frame_bgr: np.ndarray, target_fps: float = 30.0) -> dict[str, Any]:
    height, width, _ = frame_bgr.shape
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    stats = frame_stats(gray.astype(np.float32).ravel() / 255.0)
    category, reason = classify(stats)
    return {
        "frame": {"width": width, "height": height, "channels": 3,
                  "assumed_fps": target_fps},
        "frame_analysis": {
            "classification": category,
            "classification_reason": reason,
            "stats": stats,
        },
        "memory_pricing": {
            "bandwidth_bytes_per_sec": {
                "bgr_live_stream": bytes_per_second(width, height, "bgr", target_fps),
                "nv12_live_stream": bytes_per_second(width, height, "nv12", target_fps),
            },
            "format_comparison": summarise_formats(width, height),
            "pipeline_stage_costs": {
                "nv12_to_bgr_conversion_bytes": conversion_bytes(width, height, "nv12", "bgr"),
                "resize_to_224x224_rgb_bytes": resize_bytes(width, height, 224, 224, "rgb"),
                "fp32_normalization_tensor_bytes": normalise_bytes(width, height, 3, 4),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", nargs="?", help="price this file instead of capturing")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("-o", "--output", default="frame_report.json")
    parser.add_argument("--save-frame", help="also write the captured frame here")
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if frame is None:
            raise FrameError(f"could not read {args.image!r}")
    else:
        frame = grab_frame(gstreamer_pipeline())
    if args.save_frame:
        cv2.imwrite(args.save_frame, frame)

    report = frame_report(frame, args.fps)
    Path(args.output).write_text(json.dumps(report, indent=2))

    f = report["frame"]
    a = report["frame_analysis"]
    costs = report["memory_pricing"]["pipeline_stage_costs"]
    rate = report["memory_pricing"]["bandwidth_bytes_per_sec"]
    print(f"{f['width']}x{f['height']}: {a['classification']} ({a['classification_reason']})")
    print(f"  BGR stream at {args.fps:g} fps   {rate['bgr_live_stream'] / 2**20:8.1f} MiB/s")
    print(f"  NV12 stream at {args.fps:g} fps  {rate['nv12_live_stream'] / 2**20:8.1f} MiB/s")
    print(f"  NV12 -> BGR conversion   {costs['nv12_to_bgr_conversion_bytes']:>12,} bytes")
    print(f"  resize to 224x224 RGB    {costs['resize_to_224x224_rgb_bytes']:>12,} bytes")
    print(f"  uint8 -> fp32 tensor     {costs['fp32_normalization_tensor_bytes']:>12,} bytes")


if __name__ == "__main__":
    main()
