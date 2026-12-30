"""Command line: `orinscope <command>`. Every command prints JSON and can write it with --out."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from orinscope import __version__
from orinscope.core.output import to_json, write_json

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def cmd_board(a: argparse.Namespace) -> Any:
    from orinscope.device.board import board_report

    return board_report()


def cmd_software(a: argparse.Namespace) -> Any:
    from orinscope.device.software import software_report

    lock = _load_json(a.lock)["lock"] if a.lock else None
    return software_report(lock=lock)


def cmd_telemetry(a: argparse.Namespace) -> Any:
    from orinscope.device.telemetry import snapshot

    return snapshot()


def cmd_bench(a: argparse.Namespace) -> Any:
    from orinscope.bench.analysis import analyze_run
    from orinscope.bench.timer import TorchVisionWorkload, time_iterations
    from orinscope.device.telemetry import snapshot

    if a.samples:
        samples = _load_json(a.samples)
        source = str(a.samples)
    else:
        work = TorchVisionWorkload(a.model, a.batch, a.size, half=a.fp16)
        before = snapshot()
        samples = time_iterations(work, a.iterations)
        source = work.name
        return {
            "workload": source,
            "telemetry_before": before,
            "telemetry_after": snapshot(),
            "samples_ms": samples,
            "analysis": analyze_run(samples),
        }
    return {"workload": source, "analysis": analyze_run(samples)}


def cmd_cost(a: argparse.Namespace) -> Any:
    from orinscope.cost.complexity import analyze
    from orinscope.cost.graph import load_graph

    return analyze(load_graph(a.graph), a.convention)


def cmd_prune(a: argparse.Namespace) -> Any:
    from orinscope.compress import prune, weights

    ws = weights.load(a.weights)
    return {"model": ws.name, "source": ws.source, "params": ws.params, "rows": prune.sweep(ws, a.ratios)}


def cmd_quantize(a: argparse.Namespace) -> Any:
    from orinscope.compress import quantize, weights

    ws = weights.load(a.weights)
    acts = weights.generate_activations(features=256, seed=1)
    return quantize.sweep(ws, acts)


def cmd_distill(a: argparse.Namespace) -> Any:
    from orinscope.compress import distill

    d = _load_json(a.input)
    terms = [distill.loss_terms(d["teacher_logits"], d["student_logits"], d["label"], t) for t in d["temperatures"]]
    unscaled = [distill.loss_terms(d["teacher_logits"], d["student_logits"], d["label"], t, scale_t2=False) for t in d["temperatures"]]
    return {
        "temperature_table": distill.temperature_table(d["teacher_logits"], d["temperatures"], d["label"]),
        "loss_terms_t2_scaled": terms,
        "loss_terms_unscaled": unscaled,
        "epoch_trend": distill.epoch_trend(d["epochs"], d.get("alpha", 0.5)),
    }


def cmd_agree(a: argparse.Namespace) -> Any:
    from orinscope.deploy.agreement import compare

    return compare(_load_json(a.input))


def cmd_frame(a: argparse.Namespace) -> Any:
    from orinscope.vision import frames

    if a.image:
        from orinscope.vision.image import load_rgb

        frame = load_rgb(a.image)[..., ::-1]  # RGB -> BGR, as a camera delivers it
    else:
        frame = frames.capture()
    return frames.frame_report(frame, fps=a.fps)


def cmd_faces(a: argparse.Namespace) -> Any:
    import time

    from orinscope.vision import faces
    from orinscope.vision.image import load_rgb, save

    rgb = load_rgb(a.image)
    det = faces.FaceDetector(threshold=a.threshold)
    t0 = time.perf_counter()
    found = det.detect(rgb)
    ms = (time.perf_counter() - t0) * 1e3
    if a.draw:
        save(faces.draw(rgb, found), a.draw)
    return {"image": a.image, "size": [rgb.shape[1], rgb.shape[0]], "faces": [f.__dict__ for f in found], "detect_ms": ms}


def cmd_edges(a: argparse.Namespace) -> Any:
    import time

    import numpy as np

    from orinscope.vision.edges import canny
    from orinscope.vision.image import load_gray, save

    gray = load_gray(a.image)
    t0 = time.perf_counter()
    edges = canny(gray, a.low, a.high)
    ms = (time.perf_counter() - t0) * 1e3
    if a.save:
        save(edges.astype(np.uint8) * 255, a.save)
    return {"image": a.image, "size": [gray.shape[1], gray.shape[0]], "edge_fraction": float(edges.mean()), "canny_ms": ms}


def cmd_otsu(a: argparse.Namespace) -> Any:
    import numpy as np

    from orinscope.vision.image import load_gray, save
    from orinscope.vision.threshold import binarize, clean

    gray = load_gray(a.image)
    mask, t = binarize(gray)
    cleaned = clean(mask, min_area=a.min_area)
    if a.save:
        save(cleaned.astype(np.uint8) * 255, a.save)
    return {"image": a.image, "threshold": t, "foreground_fraction": float(cleaned.mean())}


def cmd_wav(a: argparse.Namespace) -> Any:
    from orinscope.audio.wav import analyze

    expected = {k: v for k, v in (("sample_rate", a.rate), ("channels", a.channels), ("bit_depth", a.bits)) if v}
    record = _load_json(a.record) if a.record else None
    return analyze(a.wav, expected, record)


def cmd_events(a: argparse.Namespace) -> Any:
    from orinscope.audio import events

    plan = _load_json(a.plan)
    problems = events.validate_plan(plan)
    out: dict[str, Any] = {
        "plan": plan,
        "problems": problems,
        "decision_latency_ms": None if problems else events.decision_latency_ms(plan),
    }
    if a.scores and not problems:
        doc = _load_json(a.scores)
        found = events.detect(doc["scores"], plan)
        out["onsets_s"] = found
        if "truth_s" in doc:
            out["match"] = events.match(found, doc["truth_s"], a.collar)
    return out


def cmd_sync(a: argparse.Namespace) -> Any:
    from orinscope.audio import sync
    from orinscope.core.stats import percentile

    out: dict[str, Any] = {"floor": sync.quantization_floor(a.hop, a.frame)}
    if a.session:
        s = _load_json(a.session)
        skew = sync.estimate_skew(s["audio_decided_s"], s["vision_decided_s"])
        out["skew"] = {k: v for k, v in skew.items() if k != "offsets_s"}
        # Measured residuals already include grid quantization, so the empirical window is read off them directly.
        out["window_grid_only"] = sync.window_for(a.target, a.hop, a.frame)
        out["window_measured_half_width_ms"] = percentile([abs(o - skew["skew_s"]) * 1e3 for o in skew["offsets_s"]], a.target * 100)
    else:
        out["window_grid_only"] = sync.window_for(a.target, a.hop, a.frame)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="orinscope", description="Measurement-first edge AI on the Jetson Orin Nano.")
    p.add_argument("--version", action="version", version=f"orinscope {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, fn, help_: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--out", help="also write the JSON report to this path")
        sp.set_defaults(fn=fn)
        return sp

    add("board", cmd_board, "hardware identity (run with sudo for PCIe link status)")
    sp = add("software", cmd_software, "software stack and GPU visibility")
    sp.add_argument("--lock", default=str(CONFIGS / "stack_lock.json"))
    add("telemetry", cmd_telemetry, "power mode, clocks, load, temperatures, power rails")
    sp = add("bench", cmd_bench, "time a torchvision model, or analyze saved samples")
    sp.add_argument("--model", default="resnet18")
    sp.add_argument("--batch", type=int, default=1)
    sp.add_argument("--size", type=int, default=224)
    sp.add_argument("--iterations", type=int, default=100)
    sp.add_argument("--fp16", action="store_true")
    sp.add_argument("--samples", help="JSON list of per-iteration milliseconds to analyze instead of running")
    sp = add("cost", cmd_cost, "static model cost from a layer graph")
    sp.add_argument("graph", nargs="?", default=str(CONFIGS / "graphs" / "resnet_tiny.json"))
    sp.add_argument("--convention", default="mac_is_two_flops")
    sp = add("prune", cmd_prune, "magnitude and channel pruning sweep with storage accounting")
    sp.add_argument("weights", nargs="?", default=str(CONFIGS / "models" / "tinyconv.json"))
    sp.add_argument("--ratios", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 0.9])
    sp = add("quantize", cmd_quantize, "precision and calibration sweep with a Pareto front")
    sp.add_argument("weights", nargs="?", default=str(CONFIGS / "models" / "tinyconv.json"))
    sp = add("distill", cmd_distill, "temperature, loss-term and epoch-trend audit for distillation")
    sp.add_argument("input", nargs="?", default=str(CONFIGS / "examples" / "distill.json"))
    sp = add("agree", cmd_agree, "latency, speedup and output agreement between two backends")
    sp.add_argument("input", nargs="?", default=str(CONFIGS / "examples" / "agreement.json"))
    sp = add("frame", cmd_frame, "frame memory cost and health (image file, or capture from the CSI camera)")
    sp.add_argument("image", nargs="?")
    sp.add_argument("--fps", type=float, default=30.0)
    sp = add("faces", cmd_faces, "RFB-320 face detection")
    sp.add_argument("image")
    sp.add_argument("--threshold", type=float, default=0.7)
    sp.add_argument("--draw", help="save an annotated copy here")
    sp = add("edges", cmd_edges, "vectorized Canny edges")
    sp.add_argument("image")
    sp.add_argument("--low", type=float, default=20.0)
    sp.add_argument("--high", type=float, default=60.0)
    sp.add_argument("--save")
    sp = add("otsu", cmd_otsu, "Otsu threshold and binary cleanup")
    sp.add_argument("image")
    sp.add_argument("--min-area", type=int, default=0)
    sp.add_argument("--save")
    sp = add("wav", cmd_wav, "WAV geometry, levels, bit use and capture record")
    sp.add_argument("wav")
    sp.add_argument("--rate", type=int)
    sp.add_argument("--channels", type=int)
    sp.add_argument("--bits", type=int)
    sp.add_argument("--record", help="JSON with the capture choices written down at recording time")
    sp = add("events", cmd_events, "validate a streaming plan and turn window scores into events")
    sp.add_argument("--plan", default=str(CONFIGS / "events_plan.json"))
    sp.add_argument("--scores", help='JSON {"scores": [...], "truth_s": [...]}')
    sp.add_argument("--collar", type=float, default=0.25)
    sp = add("sync", cmd_sync, "audio/video grid floor, skew estimate and matching window")
    sp.add_argument("--hop", type=float, default=100.0)
    sp.add_argument("--frame", type=float, default=1000.0 / 30.0)
    sp.add_argument("--target", type=float, default=0.95)
    sp.add_argument("--session", help='JSON with "audio_decided_s" and "vision_decided_s" lists')
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = args.fn(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"orinscope {args.command}: {exc}", file=sys.stderr)
        return 2
    print(to_json(report))
    if args.out:
        write_json(report, args.out)
    return 0
