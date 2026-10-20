"""Quantize a model under several precision policies and print the trade-off."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import quantize as Q
from tensors import load_model, materialise_samples, total_parameters

CONFIGS = [
    {"label": "FP32 Baseline", "precision": "fp32"},
    {"label": "FP16", "precision": "fp16"},
    {
        "label": "INT8 Per-Tensor (All)",
        "precision": "int8",
        "granularity": "per_tensor",
        "symmetric": False,
        "clip": "minmax",
        "calibration": "all",
    },
    {
        "label": "INT8 Per-Channel (All)",
        "precision": "int8",
        "granularity": "per_channel",
        "symmetric": True,
        "clip": "minmax",
        "calibration": "all",
    },
    {
        "label": "INT8 Per-Channel (Class 0 Only)",
        "precision": "int8",
        "granularity": "per_channel",
        "symmetric": True,
        "clip": "minmax",
        "calibration": "one_class",
    },
]

OBJECTIVES = {"effective_bits": -1.0, "weight_error": -1.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="tinyconv.json")
    parser.add_argument("-o", "--output", default="quantization_results.json")
    args = parser.parse_args()

    spec = load_model(args.model)
    tensors = spec["tensors"]
    samples = materialise_samples(layer="conv3", width=40, count=32, seed=spec["seed"] + 100)
    all_values = tuple(v for s in samples for v in s.data)

    rows = []
    for cfg in CONFIGS:
        calibration = Q.select_calibration(samples, cfg.get("calibration", "all"))
        rows.append(Q.precision_row(spec["name"], cfg, tensors, calibration, all_values))
    front = Q.pareto_front(rows, OBJECTIVES)

    Path(args.output).write_text(json.dumps({
        "model": spec["name"],
        "total_parameters": total_parameters(tensors),
        "objectives": OBJECTIVES,
        "pareto_front_indices": list(front),
        "configurations": rows,
    }, indent=2))

    print(f"{'configuration':<33} {'bits':>7} {'bytes':>7} {'w_err':>9} {'act_err':>9} {'clipped':>8}  front")
    for i, r in enumerate(rows):
        print(
            f"{r['label']:<33} {r['effective_bits']:>7.3f} {r['bytes_stored']:>7} "
            f"{r['weight_error']:>9.6f} {r['activation_error']:>9.6f} "
            f"{r['clipped_fraction']:>8.4f}  {'yes' if i in front else ''}"
        )


if __name__ == "__main__":
    main()
