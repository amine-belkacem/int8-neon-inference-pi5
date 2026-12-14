"""Figure for milestone 5, drawn from results/pi/m4/ and results/pi/m5/ only.

Left: each 3x3 convolution of the NEON build as a fraction of the measured
SDOT peak, milestone 4 against milestone 5.
Right: where the time of one inference goes, by kind of op, for both, with
ONNX Runtime int8 (1 thread) as a reference.

Usage:
    python scripts/plot_m5.py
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

KINDS = [("first conv (Cin 3)", MAGENTA), ("other convs", TEAL), ("ReLU-requant", YELLOW), ("everything else", GREY)]


def load(d: Path, m: int) -> tuple[dict, float]:
    s = json.loads((d / f"m{m}_summary.json").read_text(encoding="utf-8"))
    peak = max(r["gmacs_median"] for r in json.loads((d / f"m{m}_sdot_peak.json").read_text(encoding="utf-8"))
               ["results"])
    return s, peak


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--m4", type=Path, default=Path("results/pi/m4"))
    parser.add_argument("--m5", type=Path, default=Path("results/pi/m5"))
    parser.add_argument("--out", type=Path, default=Path("figures/m5_neon_pi.png"))
    args = parser.parse_args()
    s4, peak4 = load(args.m4, 4)
    s5, peak5 = load(args.m5, 5)
    ops = blob.parse((MODELS_DIR / "cnn_scratch.tq").read_bytes())
    convs = []
    for i, op in enumerate(ops):
        if op.type.name == "CONV3X3":
            (h, w, cin), (_, _, cout) = op.in_shape, op.out_shape
            convs.append((i, f"op {i}\n{cin}->{cout}", h * w * cout * 9 * cin))

    fig, (ax_eff, ax_time) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.35, 1]})

    xs = range(len(convs))
    for dx, s, peak, color, label in ((-0.2, s4, peak4, GREY, "milestone 4"), (0.2, s5, peak5, TEAL, "milestone 5")):
        op_ms = s["configurations"]["tinyq_c_neon_t1"]["op_ms_median"]
        eff = [100 * m / (op_ms[i] * 1e-3) / 1e9 / peak for i, _, m in convs]
        ax_eff.bar([x + dx for x in xs], eff, width=0.4, color=color, label=label, zorder=2)
        if color == TEAL:
            for x, e in zip(xs, eff):
                ax_eff.text(x + dx, e + 1, f"{e:.0f} %", ha="center", fontsize=8)
    ax_eff.axhline(30, color=GREY, ls="--", lw=1, label="target E7: 30 %")
    ax_eff.set_xticks(list(xs), [label for _, label, _ in convs], fontsize=8)
    ax_eff.set_ylim(0, 100)
    ax_eff.set_ylabel(f"% of the measured SDOT peak ({peak5:.1f} GMAC/s, 1 core)")
    ax_eff.set_title("Each 3x3 convolution of the NEON engine", fontsize=10)
    ax_eff.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax_eff.grid(axis="y", color="#eeeeee", zorder=0)
    ax_eff.spines[["top", "right"]].set_visible(False)

    # Right: stacked time per kind of op.
    def split(s: dict) -> list[float]:
        op_ms = s["configurations"]["tinyq_c_neon_t1"]["op_ms_median"]
        first = op_ms[convs[0][0]]
        other = sum(op_ms[i] for i, _, _ in convs[1:])
        relu = sum(t for t, op in zip(op_ms, ops) if op.type.name == "RELU_REQUANT")
        return [first, other, relu, sum(op_ms) - first - other - relu]

    rows = [("milestone 4", split(s4), s4), ("milestone 5", split(s5), s5)]
    for y, (label, parts, s) in zip((1, 0), rows):
        left = 0.0
        for (kind, color), t in zip(KINDS, parts):
            ax_time.barh(y, t, left=left, color=color, height=0.5, label=kind if y == 1 else None, zorder=2)
            left += t
        p50 = s["configurations"]["tinyq_c_neon_t1"]["p50_ms_median"]
        ax_time.text(left + 0.05, y, f"p50 {p50:.2f} ms", va="center", fontsize=9)
    ort = s5["configurations"]["ort_int8_t1"]["p50_ms_median"]
    ax_time.axvline(ort, color=VIOLET, lw=1.5)
    ax_time.text(ort - 0.08, 1.45, f"ONNX Runtime int8,\n1 thread: {ort:.2f} ms", color=VIOLET, fontsize=8,
                 ha="right")
    ax_time.set_yticks([1, 0], ["milestone 4", "milestone 5"])
    ax_time.set_ylim(-0.5, 1.9)
    ax_time.set_xlim(0, 6.2)
    ax_time.set_xlabel("time per tile (ms), sum of the per-op medians")
    ax_time.set_title("Where the time goes, NEON engine, 1 core", fontsize=10)
    ax_time.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax_time.spines[["top", "right"]].set_visible(False)

    b = s5["board"]
    fig.text(0.01, 0.01, f"{b['board']}, governor {b['cpu_governor']}. Per-op times: median of 200 profiled "
             "inferences per process, median of 3 processes; each milestone measured in its own session.",
             fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
