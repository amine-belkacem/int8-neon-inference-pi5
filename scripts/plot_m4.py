"""Figure for milestone 4, drawn from results/pi/m4/ only.

Left: latency per tile on the Raspberry Pi 5 of the three builds of my engine
(scalar, gcc -O3, NEON + SDOT) and of ONNX Runtime int8.
Right: throughput of each 3x3 convolution of the NEON build, as a fraction of
the SDOT peak measured on the same core (requirement E7).

Usage:
    python scripts/plot_m4.py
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
TEAL, VIOLET, MAGENTA, YELLOW, GREY = "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#8a8986"

MACS_PER_TILE = 211_159_552

LAT_ROWS = [
    ("tinyq_c_novec_t1", "my engine, scalar C\n(-O2 -fno-tree-vectorize)", GREY),
    ("tinyq_c_o3_t1", "my engine, gcc -O3\n(auto-vectorised)", MAGENTA),
    ("tinyq_c_neon_t1", "my engine, NEON + SDOT", TEAL),
    ("ort_int8_t1", "ONNX Runtime int8,\n1 thread", VIOLET),
    ("ort_int8_t4", "ONNX Runtime int8,\n4 threads", YELLOW),
]


def conv_macs() -> list[tuple[int, str, int]]:
    """(op index, label, MACs) of every 3x3 conv, read from the model file."""
    ops = blob.parse((MODELS_DIR / "cnn_scratch.tq").read_bytes())
    out = []
    for i, op in enumerate(ops):
        if op.type.name == "CONV3X3":
            (h, w, cin), (_, _, cout) = op.in_shape, op.out_shape
            out.append((i, f"op {i}\n{h}x{w}\n{cin}->{cout}", h * w * cout * 9 * cin))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=Path("results/pi/m4"))
    parser.add_argument("--out", type=Path, default=Path("figures/m4_neon_pi.png"))
    args = parser.parse_args()
    s = json.loads((args.dir / "m4_summary.json").read_text(encoding="utf-8"))
    cfg = s["configurations"]
    peak_json = json.loads((args.dir / "m4_sdot_peak.json").read_text(encoding="utf-8"))
    peak = max(r["gmacs_median"] for r in peak_json["results"])

    fig, (ax_lat, ax_eff) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})

    # Left: latency, log scale, dot = median p50, bar = spread of the repetitions.
    ys = list(range(len(LAT_ROWS)))[::-1]
    for y, (name, _, color) in zip(ys, LAT_ROWS):
        c = cfg[name]
        p50, lo, hi = c["p50_ms_median"], c["p50_ms_min"], c["p50_ms_max"]
        ax_lat.plot([lo, hi], [y, y], color=color, lw=4, solid_capstyle="round", zorder=2)
        ax_lat.scatter([p50], [y], color=color, s=110, zorder=3)
        gmacs = MACS_PER_TILE / (p50 * 1e-3) / 1e9
        ax_lat.text(hi * 1.18, y, f"{p50:.2f} ms ({gmacs:.1f} GMAC/s)", va="center", fontsize=8.5)
    ax_lat.set_xscale("log")
    ax_lat.set_xlim(1, 700)
    ax_lat.set_yticks(ys, [label for _, label, _ in LAT_ROWS], fontsize=8.5)
    ax_lat.set_xlabel("latency per tile, batch 1 (ms, log scale)")
    ax_lat.set_title("Latency on the Raspberry Pi 5 (median p50 of 3 x 1,000 runs)", fontsize=10)
    ax_lat.grid(axis="x", which="both", color="#eeeeee", zorder=0)
    ax_lat.spines[["top", "right"]].set_visible(False)

    # Right: per-conv throughput of the NEON build against the measured peak.
    neon_ms = cfg["tinyq_c_neon_t1"]["op_ms_median"]
    o3_ms = cfg["tinyq_c_o3_t1"]["op_ms_median"]
    convs = conv_macs()
    xs = range(len(convs))
    eff_neon = [100 * m / (neon_ms[i] * 1e-3) / 1e9 / peak for i, _, m in convs]
    eff_o3 = [100 * m / (o3_ms[i] * 1e-3) / 1e9 / peak for i, _, m in convs]
    ax_eff.bar([x - 0.2 for x in xs], eff_neon, width=0.4, color=TEAL, label="NEON + SDOT", zorder=2)
    ax_eff.bar([x + 0.2 for x in xs], eff_o3, width=0.4, color=MAGENTA, label="gcc -O3", zorder=2)
    for x, e in zip(xs, eff_neon):
        ax_eff.text(x - 0.2, e + 1, f"{e:.0f} %", ha="center", fontsize=8)
    ax_eff.axhline(30, color=GREY, ls="--", lw=1, label="target E7: 30 %")
    ax_eff.set_xticks(list(xs), [label for _, label, _ in convs], fontsize=7.5)
    ax_eff.set_ylim(0, 100)
    ax_eff.set_ylabel(f"% of the measured SDOT peak ({peak:.1f} GMAC/s, 1 core)")
    ax_eff.set_title("Each 3x3 convolution against the peak of one core", fontsize=10)
    ax_eff.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax_eff.grid(axis="y", color="#eeeeee", zorder=0)
    ax_eff.spines[["top", "right"]].set_visible(False)

    b = s["board"]
    fig.text(0.01, 0.01, f"{b['board']}, {b['system']}, governor {b['cpu_governor']}. Per-layer times: median of "
             "200 profiled inferences per process, median of 3 processes.", fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
