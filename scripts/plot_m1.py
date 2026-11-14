"""Figure for milestone 1, drawn from results/pc/m1_reference.json only.

Left: test accuracy of each way of running the model.
Right: how far apart the int8 logits are, in LSB, between my integer reference
and ONNX Runtime, with and without ORT's graph optimisations.

Usage:
    python scripts/plot_m1.py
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--result", type=Path, default=Path("results/pc/m1_reference.json"))
    parser.add_argument("--out", type=Path, default=Path("figures/m1_reference_vs_ort.png"))
    args = parser.parse_args()
    r = json.loads(args.result.read_text(encoding="utf-8"))
    acc = r["accuracy"]
    n = r["n_tiles"]

    fig, (ax_acc, ax_lsb) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})

    bars = [
        ("ORT FP32", acc["ort_fp32"], GREY),
        ("ORT int8\nno graph opt.", acc["ort_int8_no_optimisation"], MAGENTA),
        ("ORT int8\ndefault (x86)", acc["ort_int8_default"], VIOLET),
        ("my integer\nreference", acc["golden_int8_logits"], TEAL),
    ]
    xs = range(len(bars))
    # Dots, not bars: the axis does not start at 0, and bar lengths would exaggerate the gaps.
    ax_acc.scatter(list(xs), [100 * b[1] for b in bars], c=[b[2] for b in bars], s=140, zorder=3)
    ax_acc.grid(axis="y", color="#e6e6e6", zorder=0)
    for x, (_, v, _) in zip(xs, bars):
        ax_acc.text(x, 100 * v + 0.06, f"{100 * v:.2f} %\n({round(v * n)}/{n})", ha="center", va="bottom", fontsize=9)
    ax_acc.set_xlim(-0.6, len(bars) - 0.4)
    ax_acc.set_xticks(list(xs), [b[0] for b in bars], fontsize=9)
    lo = min(100 * b[1] for b in bars)
    ax_acc.set_ylim(lo - 0.6, 100 * max(b[1] for b in bars) + 0.5)
    ax_acc.set_ylabel("test accuracy (%)")
    ax_acc.set_title(f"Accuracy on the {n:,} EuroSAT test tiles")
    ax_acc.spines[["top", "right"]].set_visible(False)

    diffs = r["logit_lsb_difference"]
    series = [
        ("vs ORT int8, no graph optimisation", diffs["golden_vs_ort_no_optimisation"], TEAL, -0.2),
        ("vs ORT int8, default optimisations (x86)", diffs["golden_vs_ort_default"], VIOLET, 0.2),
    ]
    max_lsb = max(s[1]["max_lsb"] for s in series)
    for label, d, color, dx in series:
        hist = {int(k): v for k, v in d["histogram"].items()}
        ks = list(range(max_lsb + 1))
        counts = [hist.get(k, 0) for k in ks]
        ax_lsb.bar([k + dx for k in ks], counts, width=0.4, color=color,
                   label=f"{label}: {100 * d['identical_fraction']:.2f} % identical, max {d['max_lsb']} LSB")
    ax_lsb.set_yscale("log")
    ax_lsb.set_xlabel("|my int8 logit - ORT int8 logit| (LSB)")
    ax_lsb.set_ylabel(f"number of logits (of {series[0][1]['n_values']:,})")
    ax_lsb.set_title("Where my reference and ONNX Runtime disagree")
    ax_lsb.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax_lsb.spines[["top", "right"]].set_visible(False)

    env = r["environment"]
    fig.text(0.01, 0.01, f"{env['cpu']}, onnxruntime {env['onnxruntime']}, numpy {env['numpy']}. "
             "Same uint8 test tiles for every column (sha256 " + r["tiles_sha256"][:12] + "...).",
             fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
