"""Figure for milestone 3, drawn from results/pi/m3_summary.json only.

Left: median p50 latency per inference on the Raspberry Pi 5 (batch 1), with the
spread of the three repetitions and the p95. Right: peak resident memory of the
process that ran it.

Usage:
    python scripts/plot_m3.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Palette of all my figures: teal and violet first, blue and orange only as a last resort.
TEAL, VIOLET, MAGENTA, YELLOW, GREY = "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#8a8986"

MACS_PER_TILE = 211_159_552  # counted in milestone 1 (docs/SPEC.md)

# (configuration name, label, colour), top to bottom.
ROWS = [
    ("torch_fp32_t1", "PyTorch FP32, 1 thread", YELLOW),
    ("torch_fp32_t4", "PyTorch FP32, 4 threads", YELLOW),
    ("ort_fp32_t1", "ONNX Runtime FP32, 1 thread", MAGENTA),
    ("ort_fp32_t4", "ONNX Runtime FP32, 4 threads", MAGENTA),
    ("ort_int8_t1", "ONNX Runtime int8, 1 thread", VIOLET),
    ("ort_int8_t4", "ONNX Runtime int8, 4 threads", VIOLET),
    ("tinyq_c_o3_t1", "my engine, C, gcc -O3", TEAL),
    ("tinyq_c_novec_t1", "my engine, C, scalar (-O2 -fno-tree-vectorize)", TEAL),
    ("tinyq_ctypes_novec_t1", "my engine, scalar, called from Python", TEAL),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, default=Path("results/pi/m3_summary.json"))
    parser.add_argument("--out", type=Path, default=Path("figures/m3_latency_memory_pi.png"))
    args = parser.parse_args()
    s = json.loads(args.summary.read_text(encoding="utf-8"))
    cfg = s["configurations"]
    missing = [name for name, _, _ in ROWS if name not in cfg or cfg[name]["valid"] == 0]
    if missing:
        raise SystemExit(f"no valid run for: {', '.join(missing)}")

    fig, (ax_lat, ax_mem) = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True,
                                         gridspec_kw={"width_ratios": [1.6, 1]})
    ys = list(range(len(ROWS)))[::-1]
    for y, (name, _, color) in zip(ys, ROWS):
        c = cfg[name]
        p50, lo, hi, p95 = c["p50_ms_median"], c["p50_ms_min"], c["p50_ms_max"], c["p95_ms_median"]
        ax_lat.plot([lo, hi], [y, y], color=color, lw=4, solid_capstyle="round", zorder=2)
        ax_lat.scatter([p50], [y], color=color, s=90, zorder=3)
        ax_lat.scatter([p95], [y], color=color, marker="|", s=160, zorder=3)
        gmacs = MACS_PER_TILE / (p50 * 1e-3) / 1e9
        ax_lat.text(max(p95, hi) * 1.15, y, f"{p50:.2f} ms  ({gmacs:.1f} GMAC/s)", va="center", fontsize=8.5)

        rss = c["rss_peak_mb_median"]
        ax_mem.barh(y, rss, color=color, height=0.6, zorder=2)
        ax_mem.text(rss * 1.15, y, f"{rss:.1f} MB", va="center", fontsize=8.5)

    ax_lat.set_xscale("log")
    ax_lat.set_xlim(1, 600)
    ax_lat.set_yticks(ys, [label for _, label, _ in ROWS], fontsize=9)
    ax_lat.set_xlabel("latency per tile, batch 1 (ms, log scale)")
    ax_lat.set_title("Latency on the Raspberry Pi 5: dot = median p50, bar = 3 repetitions, tick = p95",
                     fontsize=10)
    ax_lat.grid(axis="x", which="both", color="#eeeeee", zorder=0)
    ax_lat.spines[["top", "right"]].set_visible(False)

    ax_mem.set_xscale("log")
    ax_mem.set_xlim(1, 1500)
    ax_mem.set_xlabel("peak resident memory (MB, log scale)")
    ax_mem.set_title("Memory (VmHWM)", fontsize=10)
    ax_mem.grid(axis="x", which="both", color="#eeeeee", zorder=0)
    ax_mem.spines[["top", "right"]].set_visible(False)

    b = s["board"]
    fig.text(0.01, 0.01, f"{b['board']}, {b['system']}, governor {b['cpu_governor']}, "
             f"{s['warmup']} warm-up + {s['runs']} timed runs x 3 processes per row. "
             "The Python rows include the interpreter in their memory.", fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
