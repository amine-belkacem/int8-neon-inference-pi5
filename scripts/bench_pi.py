"""Latency and memory benchmark on the Raspberry Pi 5 (milestone 3 protocol, docs/SPEC.md).

Every configuration runs in its own fresh process, 3 times, with the
repetitions interleaved (rep 1 of everything, then rep 2...) so slow drifts
(temperature, background activity) spread over all configurations instead of
hitting one. Per process: 20 untimed warm-up calls, then 1,000 timed calls at
batch 1 on real test tiles. Before each process the script waits (up to
COOLDOWN_MAX_S) for the CPU to cool under COOLDOWN_TARGET_C, and it reads the
firmware throttling word before and after.

    python scripts/bench_pi.py --novec build-novec --o3 build-o3 --out-dir results/pi

Writes one JSON per process in <out-dir>/bench/ and a summary in
<out-dir>/m3_summary.json. Invalid runs are kept, flagged, and left out of the
summary statistics.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tinyq import ctypes_engine, data, hw
from tinyq.model_files import MODELS_DIR

COOLDOWN_TARGET_C = 55.0
COOLDOWN_MAX_S = 180.0
TQ_BENCH_TILES = 64


def configurations(novec: Path, o3: Path, neon: Path | None = None) -> list[dict]:
    lib = novec / ctypes_engine.library_name()
    cfgs = []
    for runtime in ("torch_fp32", "ort_fp32", "ort_int8"):
        for threads in (1, 2, 4):
            cfgs.append({"name": f"{runtime}_t{threads}", "kind": "python", "runtime": runtime, "threads": threads})
    cfgs += [
        {"name": "tinyq_c_novec_t1", "kind": "c", "build": novec, "threads": 1},
        {"name": "tinyq_c_o3_t1", "kind": "c", "build": o3, "threads": 1},
        {"name": "tinyq_ctypes_novec_t1", "kind": "python", "runtime": "tinyq_ctypes", "threads": 1, "lib": lib},
    ]
    if neon is not None:
        cfgs += [{"name": f"tinyq_c_neon_t{t}", "kind": "c", "build": neon, "threads": t} for t in (1, 2, 3, 4)]
        cfgs += [
            {"name": "tinyq_ctypes_neon_t1", "kind": "python", "runtime": "tinyq_ctypes", "threads": 1,
             "lib": neon / ctypes_engine.library_name()},
        ]
    return cfgs


def overhead_configurations(novec: Path) -> list[dict]:
    """Empty calls through each Python path, to size the harness overhead (1 repetition)."""
    return [
        {"name": "overhead_torch_empty", "kind": "python", "runtime": "torch_empty", "threads": 1},
        {"name": "overhead_ort_empty", "kind": "python", "runtime": "ort_empty", "threads": 1},
        {"name": "overhead_ctypes_empty", "kind": "python", "runtime": "ctypes_empty", "threads": 1,
         "lib": novec / ctypes_engine.library_name()},
    ]


def cool_down() -> tuple[float | None, float]:
    t0 = time.monotonic()
    temp = hw.read_temperature_c()
    while temp is not None and temp > COOLDOWN_TARGET_C and time.monotonic() - t0 < COOLDOWN_MAX_S:
        time.sleep(5)
        temp = hw.read_temperature_c()
    return temp, time.monotonic() - t0


def run_one(cfg: dict, tiles_bin: Path, out_json: Path, warmup: int, runs: int) -> dict:
    if cfg["kind"] == "c":
        exe = cfg["build"] / ("tq_bench.exe" if sys.platform == "win32" else "tq_bench")
        cmd = [str(exe), str(MODELS_DIR / "cnn_scratch.tq"), str(tiles_bin), str(out_json), str(warmup), str(runs),
               str(TQ_BENCH_TILES), str(cfg["threads"])]
    else:
        cmd = [sys.executable, "-m", "tinyq.bench_worker", "--runtime", cfg["runtime"], "--threads",
               str(cfg["threads"]), "--warmup", str(warmup), "--runs", str(runs), "--tiles", str(tiles_bin),
               "--out", str(out_json)]
        if "lib" in cfg:
            cmd += ["--lib", str(cfg["lib"])]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{cfg['name']} failed:\n{proc.stdout}\n{proc.stderr}")
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    if cfg["kind"] == "c":  # normalise units of tq_bench
        raw["temperature_c"] = [None if t < 0 else t / 1000 for t in raw.pop("temperature_millic")]
        raw["cpu_freq_mhz"] = [None if f < 0 else f / 1000 for f in raw.pop("cpu_freq_khz")]
        raw["rss_peak_mb"] = None if raw["rss_peak_kb"] < 0 else raw["rss_peak_kb"] / 1024
        raw["version"] = f"tinyq tq_bench ({raw['build_flags']})"
    return raw


def summarize(records: list[dict]) -> dict:
    out = {}
    for name in sorted({r["config"] for r in records}):
        reps = [r for r in records if r["config"] == name]
        valid = [r for r in reps if r["valid"]]
        entry = {"repetitions": len(reps), "valid": len(valid), "version": reps[0]["version"],
                 "threads": reps[0]["threads"]}
        if valid:
            p50 = [r["latency"]["p50_ms"] for r in valid]
            p95 = [r["latency"]["p95_ms"] for r in valid]
            rss = [r["rss_peak_mb"] for r in valid if r.get("rss_peak_mb") is not None]
            entry.update({
                "p50_ms_median": float(np.median(p50)), "p50_ms_min": min(p50), "p50_ms_max": max(p50),
                "p95_ms_median": float(np.median(p95)), "p95_ms_min": min(p95), "p95_ms_max": max(p95),
                "rss_peak_mb_median": float(np.median(rss)) if rss else None,
            })
            if all("op_ms_median" in r for r in valid):  # tq_bench per-op profile (E7)
                entry["op_types"] = valid[0]["op_types"]
                entry["op_ms_median"] = np.median([r["op_ms_median"] for r in valid], axis=0).tolist()
                entry["kernels"] = valid[0]["kernels"]
        out[name] = entry
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--novec", type=Path, required=True, help="build dir compiled -O2 -fno-tree-vectorize")
    parser.add_argument("--o3", type=Path, required=True, help="build dir compiled -O3")
    parser.add_argument("--neon", type=Path, default=None, help="build dir with TQ_KERNELS=neon (milestone 4 on)")
    parser.add_argument("--summary", default="m3_summary.json", help="file name of the summary in --out-dir")
    parser.add_argument("--tiles", type=Path, default=data.DEFAULT_TILES)
    parser.add_argument("--out-dir", type=Path, default=Path("results/pi"))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--only", nargs="*", default=None, help="run only these configuration names")
    args = parser.parse_args()

    tiles, _, tiles_sha = data.load_tiles(args.tiles)
    bench_dir = args.out_dir / "bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    tiles_bin = bench_dir / "bench_tiles.bin"
    tiles_bin.write_bytes(np.ascontiguousarray(tiles[:TQ_BENCH_TILES]).tobytes())

    cfgs = configurations(args.novec, args.o3, args.neon)
    plan = [(rep, c) for rep in range(1, args.repetitions + 1) for c in cfgs] + [(1, c) for c in overhead_configurations(args.novec)]
    if args.only:
        plan = [(rep, c) for rep, c in plan if c["name"] in args.only]
    board = hw.board_info()
    print(json.dumps(board, indent=1))
    if board["cpu_governor"] not in (None, "performance"):
        print(f"WARNING: CPU governor is {board['cpu_governor']!r}, the protocol asks for 'performance'")

    records = []
    for k, (rep, cfg) in enumerate(plan, 1):
        start_temp, waited = cool_down()
        before = hw.read_throttled()
        out_json = bench_dir / f"{cfg['name']}_rep{rep}.json"
        print(f"[{k}/{len(plan)}] {cfg['name']} rep {rep} (start {start_temp} C after {waited:.0f} s) ...",
              flush=True)
        rec = run_one(cfg, tiles_bin, out_json, args.warmup, args.runs)
        after = hw.read_throttled()
        valid, reasons = hw.run_is_valid(rec["cpu_freq_mhz"], rec["temperature_c"], before, after)
        rec.update({
            "config": cfg["name"], "repetition": rep, "threads": cfg["threads"],
            "latency": hw.latency_stats(rec["latencies_ms"]), "valid": valid, "invalid_reasons": reasons,
            "throttled_before": before, "throttled_after": after, "start_temperature_c": start_temp,
            "cooldown_waited_s": waited, "board": board, "tiles_sha256": tiles_sha,
            "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        out_json.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        records.append(rec)
        lat = rec["latency"]
        flag = "" if valid else f"  INVALID: {'; '.join(reasons)}"
        print(f"    p50 {lat['p50_ms']:.3f} ms  p95 {lat['p95_ms']:.3f} ms  RSS {rec.get('rss_peak_mb')} MB{flag}",
              flush=True)

    tiles_bin.unlink()
    summary = {"board": board, "tiles_sha256": tiles_sha, "warmup": args.warmup, "runs": args.runs,
               "configurations": summarize(records)}
    (args.out_dir / args.summary).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary["configurations"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
