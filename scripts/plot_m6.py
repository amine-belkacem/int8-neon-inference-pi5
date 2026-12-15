"""Figure for milestone 6, drawn from results/pi/m6/ only.

Left: latency of one tile against the number of threads, NEON engine (1 to 4)
and ONNX Runtime int8 (1, 2, 4), with the ideal linear scaling of the engine.
Right: speed-up of each op group from 1 to 4 threads, from the per-op profile.

Usage:
    python scripts/plot_m6.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tinyq import blob  # noqa: E402
from tinyq.model_files import MODELS_DIR  # noqa: E402

# Palette of all my figures: teal and violet first, blue and orange only as a last resort.
TEAL, VIOLET, MAGENTA, YELLOW, GREEN, GREY = "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#008300", "#8a8986"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--m6", type=Path, default=Path("results/pi/m6"))
    parser.add_argument("--out", type=Path, default=Path("figures/m6_threads_pi.png"))
    args = parser.parse_args()
    s = json.loads((args.m6 / "m6_summary.json").read_text(encoding="utf-8"))
    cfg = s["configurations"]
    ops = blob.parse((MODELS_DIR / "cnn_scratch.tq").read_bytes())

    fig, (ax_lat, ax_op) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.2]})

    # Left: latency against threads.
    neon_t = [t for t in (1, 2, 3, 4) if f"tinyq_c_neon_t{t}" in cfg]
    neon = [cfg[f"tinyq_c_neon_t{t}"]["p50_ms_median"] for t in neon_t]
    ort_t = [t for t in (1, 2, 4) if f"ort_int8_t{t}" in cfg]
    ort = [cfg[f"ort_int8_t{t}"]["p50_ms_median"] for t in ort_t]
    ax_lat.plot(neon_t, [neon[0] / t for t in neon_t], color=GREY, ls="--", lw=1, label="engine, ideal 1/n")
    ax_lat.plot(neon_t, neon, "o-", color=TEAL, lw=2, label="this engine (NEON + SDOT)")
    ax_lat.plot(ort_t, ort, "s-", color=VIOLET, lw=2, label="ONNX Runtime int8")
    for t, v in zip(neon_t, neon):
        ax_lat.text(t + 0.06, v, f"{v:.2f}", color=TEAL, fontsize=8.5, va="bottom")
    for t, v in zip(ort_t, ort):
        ax_lat.text(t + 0.06, v, f"{v:.2f}", color=VIOLET, fontsize=8.5, va="bottom")
    ax_lat.set_xticks([1, 2, 3, 4])
    ax_lat.set_xlabel("threads")
    ax_lat.set_ylabel("latency per tile, p50 (ms)")
    ax_lat.set_ylim(0, max(ort + neon) * 1.12)
    ax_lat.set_title("Latency against the number of threads", fontsize=10)
    ax_lat.legend(frameon=False, fontsize=8.5)
    ax_lat.grid(axis="y", color="#eeeeee", zorder=0)
    ax_lat.spines[["top", "right"]].set_visible(False)

    # Right: per-op speed-up 1 -> 4 threads, for the ops that are split between threads.
    t1 = cfg["tinyq_c_neon_t1"]["op_ms_median"]
    t4 = cfg[f"tinyq_c_neon_t{neon_t[-1]}"]["op_ms_median"]
    labels, speed, colors = [], [], []
    for i, op in enumerate(ops):
        kind = op.type.name
        if kind not in ("CONV3X3", "RELU_REQUANT"):
            continue
        h, w, c = op.out_shape
        labels.append(f"op {i}\n{h}x{w}\n{c} ch")
        speed.append(t1[i] / t4[i])
        colors.append(TEAL if kind == "CONV3X3" else YELLOW)
    xs = range(len(labels))
    ax_op.bar(xs, speed, color=colors, zorder=2)
    for x, v in zip(xs, speed):
        ax_op.text(x, v + 0.05, f"{v:.1f}", ha="center", fontsize=7.5)
    ax_op.axhline(neon_t[-1], color=GREY, ls="--", lw=1)
    ax_op.text(len(labels) - 0.5, neon_t[-1] + 0.05, f"ideal {neon_t[-1]}x", color=GREY, fontsize=8, ha="right")
    ax_op.set_xticks(list(xs), labels, fontsize=7)
    ax_op.set_ylim(0, neon_t[-1] + 0.6)
    ax_op.set_ylabel(f"speed-up, 1 -> {neon_t[-1]} threads (per-op medians)")
    ax_op.set_title("Per op: convolutions (teal) and ReLU-requant (yellow)", fontsize=10)
    ax_op.grid(axis="y", color="#eeeeee", zorder=0)
    ax_op.spines[["top", "right"]].set_visible(False)

    b = s["board"]
    fig.text(0.01, 0.01, f"{b['board']}, governor {b['cpu_governor']}. Latency: median of 3 interleaved processes "
             "x 1,000 runs. Per-op times: median of 200 profiled inferences per process.", fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
