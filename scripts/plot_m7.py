"""Final figure (milestone 7): every runtime on the Raspberry Pi 5, from results/pi/m7/ only.

Left: latency against peak memory, one point per runtime and thread count,
with the Pareto front (no other point is both faster and smaller).
Right: top-1 accuracy on the 4,050 test tiles against latency.

Usage:
    python scripts/plot_m7.py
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
TEAL, VIOLET, MAGENTA, YELLOW, GREEN, GREY = "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#008300", "#8a8986"

# (config prefix, label, colour, marker, accuracy key)
FAMILIES = [
    ("tinyq_c_neon", "my engine, NEON + SDOT (C)", TEAL, "o", "engine"),
    ("tinyq_c_o3", "my engine, gcc -O3 (C)", GREEN, "D", "engine"),
    ("tinyq_c_novec", "my engine, scalar (C)", GREY, "D", "engine"),
    ("ort_int8", "ONNX Runtime int8", VIOLET, "s", "ort_int8_default"),
    ("ort_fp32", "ONNX Runtime FP32", MAGENTA, "s", "ort_fp32"),
    ("torch_fp32", "PyTorch FP32", YELLOW, "^", "torch_fp32"),
]


def points(summary: dict, accuracy: dict, engine_acc: float) -> list[dict]:
    out = []
    for name, c in summary["configurations"].items():
        for prefix, label, color, marker, acc_key in FAMILIES:
            if name.startswith(prefix + "_t") and c.get("valid", 0) > 0:
                acc = engine_acc if acc_key == "engine" else accuracy[acc_key]
                out.append({"name": name, "family": label, "color": color, "marker": marker,
                            "threads": c["threads"], "ms": c["p50_ms_median"], "mb": c["rss_peak_mb_median"],
                            "acc": 100 * acc})
    return out


def front(pts: list[dict], better) -> list[dict]:
    """Points that no other point beats on both axes."""
    return [p for p in pts if not any(better(q, p) for q in pts if q is not p)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--m7", type=Path, default=Path("results/pi/m7"))
    parser.add_argument("--out", type=Path, default=Path("figures/m7_pareto_pi.png"))
    args = parser.parse_args()
    s = json.loads((args.m7 / "m7_summary.json").read_text(encoding="utf-8"))
    acc = json.loads((args.m7 / "m7_accuracy.json").read_text(encoding="utf-8"))["accuracy"]
    bit = json.loads((args.m7 / "m7_bitexact_neon_t1.json").read_text(encoding="utf-8"))
    pts = points(s, acc, bit["accuracy_engine_int8_logits"])

    fig, (ax_mem, ax_acc) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: latency against memory.
    for label in [f[1] for f in FAMILIES]:
        fam = [p for p in pts if p["family"] == label]
        if not fam:
            continue
        ax_mem.scatter([p["ms"] for p in fam], [p["mb"] for p in fam], color=fam[0]["color"],
                       marker=fam[0]["marker"], s=46, label=label, zorder=3)
        for p in fam:
            ax_mem.annotate(f"{p['threads']}t", (p["ms"], p["mb"]), textcoords="offset points",
                            xytext=(5, -11) if p["name"].startswith("ort_fp32") or p["name"] == "torch_fp32_t2"
                            else (-15, 4) if p["name"] == "torch_fp32_t4" else (5, 4),
                            fontsize=7, color=p["color"])
    pf = sorted(front(pts, lambda q, p: q["ms"] <= p["ms"] and q["mb"] <= p["mb"]
                      and (q["ms"], q["mb"]) != (p["ms"], p["mb"])), key=lambda p: p["ms"])
    ax_mem.step([p["ms"] for p in pf], [p["mb"] for p in pf], where="post", color=GREY, ls="--", lw=1, zorder=2,
                label="Pareto front (latency, memory)")
    ax_mem.set_xscale("log")
    ax_mem.set_yscale("log")
    ax_mem.set_xlabel("latency per tile, p50 (ms, log scale)")
    ax_mem.set_ylabel("peak memory of the process, VmHWM (MB, log scale)")
    ax_mem.set_title("Latency and memory, every runtime and thread count", fontsize=10)
    ax_mem.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax_mem.grid(color="#eeeeee", zorder=0, which="both")
    ax_mem.spines[["top", "right"]].set_visible(False)

    # Right: accuracy against latency.
    for p in pts:
        ax_acc.scatter(p["ms"], p["acc"], color=p["color"], marker=p["marker"], s=46, zorder=3)
    pa = sorted(front(pts, lambda q, p: q["ms"] <= p["ms"] and q["acc"] >= p["acc"]
                      and (q["ms"], q["acc"]) != (p["ms"], p["acc"])), key=lambda p: p["ms"])
    ax_acc.step([p["ms"] for p in pa], [p["acc"] for p in pa], where="post", color=GREY, ls="--", lw=1, zorder=2)
    fastest = min(pts, key=lambda p: p["ms"])
    best_fp = min((p for p in pts if p["acc"] == max(q["acc"] for q in pts)), key=lambda p: p["ms"])
    for p in (fastest, best_fp):
        ax_acc.annotate(f"{p['family']}, {p['threads']}t\n{p['ms']:.2f} ms, {p['acc']:.2f} %", (p["ms"], p["acc"]),
                        textcoords="offset points", xytext=(8, -22 if p is fastest else 8), fontsize=7.5,
                        color=p["color"])
    ax_acc.set_xscale("log")
    lo = min(p["acc"] for p in pts)
    hi = max(p["acc"] for p in pts)
    ax_acc.set_ylim(lo - 0.3, hi + 0.3)
    ax_acc.set_xlabel("latency per tile, p50 (ms, log scale)")
    ax_acc.set_ylabel("top-1 accuracy, 4,050 EuroSAT test tiles (%)")
    ax_acc.set_title(f"Accuracy against latency (int8 costs {hi - lo:.2f} points here)", fontsize=10)
    ax_acc.grid(color="#eeeeee", zorder=0, which="both")
    ax_acc.spines[["top", "right"]].set_visible(False)

    b = s["board"]
    fig.text(0.01, 0.01, f"{b['board']}, governor {b['cpu_governor']}, all points from one session. Latency: "
             "median of 3 interleaved processes x 1,000 runs, batch 1. Python runtimes include the Python call.",
             fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"-> {args.out}")
    for p in pf:
        print(f"front: {p['name']:<22} {p['ms']:8.3f} ms {p['mb']:7.1f} MB {p['acc']:.2f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
