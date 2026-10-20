"""Sweep a model across pruning ratios and print what each prune removed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import prune
from tensors import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="tinyconv.json")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75])
    parser.add_argument("--storage", choices=prune.STORAGE_FORMS, default=None)
    parser.add_argument("--mask-encoding", choices=("framework", "bitmap"), default="framework")
    parser.add_argument("-o", "--output", default="prune_sweep.json")
    args = parser.parse_args()

    model = load_model(args.model)
    rows = prune.sweep_model(
        model, args.ratios, storage=args.storage, mask_encoding=args.mask_encoding
    )
    Path(args.output).write_text(json.dumps(rows, indent=2))

    print(f"{'granularity':<10} {'ratio':>6} {'zeroed':>8} {'reduced':>8} {'bytes':>8}  removal")
    for r in rows:
        print(
            f"{r['granularity']:<10} {r['nominal_ratio']:>6.2f} "
            f"{r['zeroed_fraction']:>8.3f} {r['achieved_reduction']:>8.3f} "
            f"{r['bytes_stored']:>8}  {r['removal']}"
        )


if __name__ == "__main__":
    main()
