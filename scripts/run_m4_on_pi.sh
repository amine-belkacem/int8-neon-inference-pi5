#!/usr/bin/env bash
# Milestone 4 on the Raspberry Pi 5: the NEON + SDOT engine.
#
#   bash scripts/run_m4_on_pi.sh            # about 25 minutes
#   bash scripts/run_m4_on_pi.sh --quick    # 1 repetition x 50 runs, to check the setup
#
# Run it from the repository root, after scripts/run_on_pi.sh has created
# .venv-pi once, with the CPU governor set to 'performance':
#   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
# It stops at the first failed step and says which one.

set -euo pipefail

QUICK=0
if [[ "${1:-}" == "--quick" ]]; then
    QUICK=1
fi

step() { printf '\n==== %s ====\n' "$1"; }
fail() { printf '\nECHEC: %s\n' "$1" >&2; exit 1; }

PY=.venv-pi/bin/python
OUT=results/pi/m4
[[ "${QUICK}" == 1 ]] && OUT=results/pi-quick/m4

step "1/6 Checking the machine"
[[ "$(uname -m)" == "aarch64" ]] || fail "this is $(uname -m), not aarch64"
[[ -f data/test_tiles.npz ]] || fail "data/test_tiles.npz is missing: copy it from the PC"
[[ -x "${PY}" ]] || fail ".venv-pi is missing: run scripts/run_on_pi.sh once first"
"${PY}" -m pip install -e . --no-deps > /dev/null
GOV="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
echo "governor: ${GOV}"
[[ "${GOV}" == "performance" ]] || echo "WARNING: governor is not 'performance'; runs whose clock moves will be flagged invalid"
mkdir -p "${OUT}"

step "2/6 Building scalar (-O2 -fno-tree-vectorize), -O3 and NEON (-O3 + SDOT kernels)"
"${PY}" scripts/gen_vectors.py --tiles tests/data/test_tiles_32.npz --count 8 --out build-pi-vectors/vectors.bin
COMMON=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS=-mcpu=cortex-a76 -DTQ_EXPECT_DOTPROD=1
        "-DTQ_VECTORS=$PWD/build-pi-vectors/vectors.bin")
cmake -S . -B build-novec "${COMMON[@]}" "-DCMAKE_C_FLAGS_RELEASE=-O2 -fno-tree-vectorize -DNDEBUG" \
      -DTQ_KERNELS=scalar > /dev/null
cmake -S . -B build-o3 "${COMMON[@]}" "-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG" -DTQ_KERNELS=scalar > /dev/null
cmake -S . -B build-neon "${COMMON[@]}" "-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG" -DTQ_KERNELS=neon > /dev/null
for b in novec o3 neon; do
    cmake --build "build-${b}" -j4 > /dev/null
    ctest --test-dir "build-${b}" --output-on-failure > /dev/null || fail "C tests failed (build-${b})"
    echo "build-${b}: all C tests pass"
done
"${PY}" -m pytest -q > /dev/null || fail "Python tests failed"
echo "Python tests pass"

step "3/6 Bit-exactness of the NEON build (4,050 tiles, 22 ops each)"
"${PY}" scripts/check_bitexact.py --runner build-neon/tq_run --reference results/pc/golden_reference.npz \
    --build-label "Pi 5, build-neon" --out "${OUT}/m4_bitexact_neon.json" | tail -n 1

step "4/6 SDOT peak of one core (pinned to core 3)"
ITERS=20000000
[[ "${QUICK}" == 1 ]] && ITERS=2000000
taskset -c 3 build-neon/sdot_peak "${OUT}/m4_sdot_peak.json" "${ITERS}"

step "5/6 Latency: scalar, -O3, NEON and ONNX Runtime int8, interleaved"
REPS=3
RUNS=1000
if [[ "${QUICK}" == 1 ]]; then
    REPS=1
    RUNS=50
fi
"${PY}" scripts/bench_pi.py --novec build-novec --o3 build-o3 --neon build-neon --out-dir "${OUT}" \
    --summary m4_summary.json --repetitions "${REPS}" --runs "${RUNS}" \
    --only tinyq_c_novec_t1 tinyq_c_o3_t1 tinyq_c_neon_t1 tinyq_ctypes_neon_t1 ort_int8_t1 ort_int8_t4 \
    | tail -n 3

step "6/6 Packing the results"
ARCHIVE="results_pi_m4_$(date +%Y%m%d_%H%M).tar.gz"
tar czf "${ARCHIVE}" "${OUT}"
printf '\nDone: %s\n' "${ARCHIVE}"
