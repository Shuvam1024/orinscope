"""Regenerate the README figures (needs matplotlib: pip install matplotlib).

Figures are drawn only from data in this repository: the A/V session recorded
on the Jetson, and the pruning sweep computed on the fixture weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from orinscope.audio.sync import coverage, estimate_skew  # noqa: E402
from orinscope.compress import prune, weights  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
INK, BLUE, RED, GRAY = "#111111", "#2563eb", "#dc2626", "#9ca3af"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK})


def av_sync() -> None:
    s = json.loads((ROOT / "data/measurements/av_sync_session.json").read_text())
    est = estimate_skew(s["audio_decided_s"], s["vision_decided_s"])
    resid = sorted(abs(o - est["skew_s"]) * 1e3 for o in est["offsets_s"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
    a.plot(s["audio_decided_s"], [o * 1e3 for o in est["offsets_s"]], "o", color=BLUE, ms=5)
    a.axhline(est["skew_s"] * 1e3, color=RED, lw=1.2, label=f"median skew {est['skew_s'] * 1e3:.0f} ms")
    a.set(xlabel="audio decision time (s)", ylabel="audio - camera (ms)", title="Skew per paired knock")
    a.legend(frameon=False)
    hop, frame = s["hop_ms"], s["frame_ms"]
    hs = [i * 1.0 for i in range(0, 161)]
    b.plot(hs, [coverage(h, hop, frame) for h in hs], color=GRAY, label="grid floor alone (theory)")
    b.step(resid, [(i + 1) / len(resid) for i in range(len(resid))], where="post", color=BLUE, label="measured residuals")
    b.set(xlabel="window half-width (ms)", ylabel="fraction of pairs covered", title="Matching-window coverage", ylim=(0, 1.02))
    b.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "av_sync.png", dpi=160)


def pruning() -> None:
    ws = weights.load(ROOT / "configs/models/tinyconv.json")
    rows = prune.sweep(ws, [0.0, 0.25, 0.5, 0.75, 0.9])
    mask = [r for r in rows if r["method"] == "magnitude mask"]
    chan = [r for r in rows if r["method"] == "L2 channel removal"]
    x = [r["ratio"] for r in mask]
    kb = 1 / 1024
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(x, [r["bytes_dense"] * kb for r in mask], "o-", color=GRAY, label="magnitude mask, dense file")
    ax.plot(x, [r["bytes_masked"] * kb for r in mask], "s--", color=RED, label="magnitude mask, dense + bitmap")
    ax.plot(x, [r["bytes_sparse"] * kb for r in mask], "^-", color="#f59e0b", label="magnitude mask, sparse (value + index)")
    ax.plot(x, [r["bytes_dense"] * kb for r in chan], "o-", color=BLUE, label="channel removal, dense file")
    ax.set(xlabel="requested pruning ratio", ylabel="stored size (KiB)", title="Zeroing weights is not removing them")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "pruning_storage.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    av_sync()
    pruning()
    print(f"wrote figures to {OUT}")
