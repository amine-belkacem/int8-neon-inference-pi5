#!/usr/bin/env bash
# Milestone 3 on the Raspberry Pi 5: build, check, measure, pack the results.
#
#   bash scripts/run_on_pi.sh            # everything (about 40 minutes, plus the first pip install)
#   bash scripts/run_on_pi.sh --quick    # 1 repetition x 50 runs, to check the setup (~5 min)
#
# Run it from the repository root, with data/test_tiles.npz copied from the PC.
# It stops at the first failed step and says which one.

set -euo pipefail

QUICK=0
if [[ "${1:-}" == "--quick" ]]; then
    QUICK=1
fi

step() { printf '\n==== %s ====\n' "$1"; }
fail() { printf '\nECHEC: %s\n' "$1" >&2; exit 1; }

step "1/7 Checking the machine"
[[ "$(uname -m)" == "aarch64" ]] || fail "this is $(uname -m), not aarch64"
MODEL="$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)"
echo "board: ${MODEL}"
[[ "${MODEL}" == *"Raspberry Pi 5"* ]] || echo "WARNING: not a Raspberry Pi 5, results will not match the README"
[[ -f data/test_tiles.npz ]] || fail "data/test_tiles.npz is missing: copy it from the PC (USB stick)"
for tool in gcc cmake python3; do
    command -v "${tool}" > /dev/null || fail "${tool} not found: sudo apt install -y build-essential cmake python3-venv python3-dev"
done

step "2/7 Python environment (.venv-pi)"
if [[ ! -d .venv-pi ]]; then
    python3 -m venv .venv-pi
fi
PY=.venv-pi/bin/python
"${PY}" -m pip install --upgrade pip > /dev/null
"${PY}" -m pip install -r requirements-pi.txt
"${PY}" -m pip install -e . --no-deps > /dev/null

step "3/7 CPU governor"
GOV="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
echo "governor: ${GOV}"
if [[ "${GOV}" != "performance" ]]; then
    echo "Switching to 'performance' until the next reboot (asks for your password):"
    echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null \
        || echo "WARNING: could not change the governor; runs whose clock moves will be flagged invalid"
fi

step "4/7 Building the engine twice (scalar -O2 -fno-tree-vectorize, and -O3)"
"${PY}" scripts/gen_vectors.py --tiles tests/data/test_tiles_32.npz --count 8 --out build-pi-vectors/vectors.bin
cmake -S . -B build-novec -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="-mcpu=cortex-a76" \
      "-DCMAKE_C_FLAGS_RELEASE=-O2 -fno-tree-vectorize -DNDEBUG" -DTQ_EXPECT_DOTPROD=1 \
      -DTQ_VECTORS="$PWD/build-pi-vectors/vectors.bin" > /dev/null
cmake -S . -B build-o3 -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="-mcpu=cortex-a76" \
      "-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG" -DTQ_EXPECT_DOTPROD=1 \
      -DTQ_VECTORS="$PWD/build-pi-vectors/vectors.bin" > /dev/null
cmake --build build-novec -j4
cmake --build build-o3 -j4
ctest --test-dir build-novec --output-on-failure || fail "C tests failed (build-novec)"
ctest --test-dir build-o3 --output-on-failure || fail "C tests failed (build-o3)"
"${PY}" -m pytest -q || fail "Python tests failed"

if [[ "${QUICK}" == 1 ]]; then
    OUT=results/pi-quick
    mkdir -p "${OUT}"
    step "5/7 and 6/7 skipped in --quick mode"
    step "7/7 Benchmark, quick: 1 repetition x 50 runs (numbers not for publication)"
    "${PY}" scripts/bench_pi.py --novec build-novec --o3 build-o3 --out-dir "${OUT}" --repetitions 1 --runs 50
else
    OUT=results/pi
    mkdir -p "${OUT}"
    step "5/7 Bit-exactness on the Pi (4,050 tiles, both builds)"
    for b in novec o3; do
        "${PY}" scripts/check_bitexact.py --runner "build-${b}/tq_run" --reference results/pc/golden_reference.npz \
            --build-label "Pi 5, build-${b}" --out "${OUT}/m3_bitexact_${b}.json" | tail -n 1
    done
    step "6/7 Accuracy of every runtime and requirement E4"
    "${PY}" scripts/eval_pi.py --out "${OUT}/m3_accuracy.json"
    step "7/7 Latency and memory benchmark (3 repetitions x 1,000 runs per configuration)"
    "${PY}" scripts/bench_pi.py --novec build-novec --o3 build-o3 --out-dir "${OUT}"
fi

ARCHIVE="results_pi_$(date +%Y%m%d_%H%M).tar.gz"
tar czf "${ARCHIVE}" "${OUT}"
printf '\nDone. Copy %s to the USB stick and bring it back to the PC.\n' "${ARCHIVE}"
