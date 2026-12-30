"""Check a WAV capture before anything listens to it.

* geometry: the header agrees with what the session asked for, and the data
  chunk divides into whole frames (a remainder means the write was cut off)
* level: peak and RMS in dBFS, crest factor, samples at the rail
* resolution: how many of the quantizer's bits the signal actually reaches
* record: which capture choices exist only if someone wrote them down
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

DB_PER_BIT = 20 * math.log10(2)  # ~6.02 dB

# Capture choices that shape a recording. Only the first three live in the WAV header.
CAPTURE_CHOICES = (
    "sample_rate",
    "channels",
    "bit_depth",
    "device_name",
    "capture_gain",
    "mic_distance_cm",
    "mic_polar_pattern",
    "room_treatment",
    "ambient_noise",
    "preamp",
    "highpass_hz",
    "target_signal",
    "operator_notes",
)
IN_HEADER = CAPTURE_CHOICES[:3]


def parse_header(data: bytes) -> dict[str, Any]:
    """Walk the RIFF chunks and return the fmt fields plus the data chunk's location and size."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos, fmt, data_at, data_size = 12, None, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos : pos + 4], struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        body = pos + 8
        if cid == b"fmt ":
            tag, ch, rate, byte_rate, align, bits = struct.unpack("<HHIIHH", data[body : body + 16])
            fmt = {"format_tag": tag, "channels": ch, "sample_rate": rate, "byte_rate": byte_rate, "block_align": align, "bit_depth": bits}
        elif cid == b"data":
            data_at, data_size = body, size
            break
        pos = body + size + (size & 1)
    if fmt is None or data_at is None:
        raise ValueError("missing fmt or data chunk")
    available = len(data) - data_at
    return {**fmt, "data_offset": data_at, "data_bytes_declared": data_size, "data_bytes_present": min(data_size, available)}


def geometry(header: dict[str, Any], expected: dict[str, int] | None = None) -> dict[str, Any]:
    align = header["channels"] * header["bit_depth"] // 8
    present = header["data_bytes_present"]
    frames, remainder = divmod(present, align) if align else (0, present)
    mismatches = []
    for key, want in (expected or {}).items():
        if key in header and header[key] != want:
            mismatches.append({"field": key, "expected": want, "header": header[key]})
    if header["block_align"] != align:
        mismatches.append({"field": "block_align", "expected": align, "header": header["block_align"]})
    if header["byte_rate"] != header["sample_rate"] * align:
        mismatches.append({"field": "byte_rate", "expected": header["sample_rate"] * align, "header": header["byte_rate"]})
    truncated = header["data_bytes_present"] < header["data_bytes_declared"]
    return {
        "frames": frames,
        "seconds": frames / header["sample_rate"] if header["sample_rate"] else 0.0,
        "remainder_bytes": remainder,
        "whole_frames": remainder == 0,
        "truncated": truncated,
        "mismatches": mismatches,
        "ok": not mismatches and remainder == 0 and not truncated,
    }


def samples(data: bytes, header: dict[str, Any]) -> np.ndarray:
    """Samples as float in [-1, 1), shape (frames, channels). Supports 8/16/24/32-bit PCM."""
    raw = data[header["data_offset"] : header["data_offset"] + header["data_bytes_present"]]
    bits, ch = header["bit_depth"], header["channels"]
    width = bits // 8
    raw = raw[: len(raw) - len(raw) % (width * ch)]
    if bits == 8:
        x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128) / 128
    elif bits == 16:
        x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768
    elif bits == 24:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float64) / (1 << 23)
    elif bits == 32:
        x = np.frombuffer(raw, "<i4").astype(np.float64) / 2**31
    else:
        raise ValueError(f"unsupported bit depth {bits}")
    return x.reshape(-1, ch)


def dbfs(amplitude: float) -> float | None:
    return 20 * math.log10(amplitude) if amplitude > 0 else None


def levels(
    x: np.ndarray, bit_depth: int, peak_max_dbfs: float = -1.0, peak_min_dbfs: float = -40.0, clip_rate_max: float = 1e-3
) -> dict[str, Any]:
    if x.size == 0:
        raise ValueError("no samples")
    peak = float(np.abs(x).max())
    rms = float(np.sqrt(np.mean(x**2)))
    rail = 1.0 - 1.0 / 2 ** (bit_depth - 1)
    clipped = int(np.count_nonzero(np.abs(x) >= rail))
    pk, rm = dbfs(peak), dbfs(rms)
    full_range = bit_depth * DB_PER_BIT
    used = max(0.0, min(bit_depth, bit_depth + pk / DB_PER_BIT)) if pk is not None else 0.0
    verdict = []
    if pk is None:
        verdict.append("silent")
    else:
        if pk > peak_max_dbfs or clipped / x.size > clip_rate_max:
            verdict.append("too hot")
        if pk < peak_min_dbfs:
            verdict.append("too quiet")
    return {
        "peak": peak,
        "rms": rms,
        "peak_dbfs": pk,
        "rms_dbfs": rm,
        "crest_db": (pk - rm) if pk is not None and rm is not None else None,
        "clipped_samples": clipped,
        "clip_rate": clipped / x.size,
        "full_scale_range_db": full_range,
        "bits_in_use": used,
        "bits_unused": bit_depth - used,
        "issues": verdict,
        "usable": not verdict,
    }


def record_audit(record: dict[str, Any] | None) -> dict[str, Any]:
    record = record or {}
    present = [k for k in CAPTURE_CHOICES if record.get(k) not in (None, "")]
    blank = [k for k in CAPTURE_CHOICES if k in record and record[k] in (None, "")]
    missing = [k for k in CAPTURE_CHOICES if k not in present]
    return {
        "present": present,
        "missing": missing,
        "blank": blank,
        "complete": not missing,
        "recoverable_from_header": list(IN_HEADER),
        "only_if_written_down": [k for k in CAPTURE_CHOICES if k not in IN_HEADER],
    }


def analyze(path: str | Path, expected: dict[str, int] | None = None, record: dict[str, Any] | None = None) -> dict[str, Any]:
    data = Path(path).read_bytes()
    header = parse_header(data)
    x = samples(data, header)
    rec = {"sample_rate": header["sample_rate"], "channels": header["channels"], "bit_depth": header["bit_depth"], **(record or {})}
    return {
        "file": Path(path).name,
        "header": header,
        "geometry": geometry(header, expected),
        "levels": levels(x, header["bit_depth"]),
        "record": record_audit(rec),
    }


def write_wav(path: str | Path, x: np.ndarray, rate: int, bits: int = 16) -> Path:
    """Write float samples in [-1, 1] as PCM (used by tests and synthetic demos)."""
    import wave

    x = np.atleast_2d(np.asarray(x, dtype=np.float64).T).T
    scale = 2 ** (bits - 1) - 1
    ints = np.clip(np.round(x * scale), -scale - 1, scale)
    dtype = {16: "<i2", 32: "<i4"}[bits]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(bits // 8)
        w.setframerate(rate)
        w.writeframes(ints.astype(dtype).tobytes())
    return Path(path)
