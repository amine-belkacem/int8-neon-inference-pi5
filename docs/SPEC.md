# Specification

I froze this document before writing any engine code. When a later milestone misses a target, I keep the target here and explain the miss in the README, instead of quietly moving the goalposts.

## Goal

Run my EuroSAT land-use CNN in int8 on a Raspberry Pi 5 with an inference engine I write myself in C, then in NEON. The engine has to match an integer reference model bit for bit. I then compare it, with measured numbers, against PyTorch FP32 and ONNX Runtime (FP32 and int8) on accuracy, p50/p95 latency and memory.

What I want to be able to say at the end is not "I called `session.run()`", but "here is what happens to every byte between the input tile and the logits, and here is why it runs at this speed".

## The workload

The model is the from-scratch CNN of [eurosat-onboard-transfer](https://github.com/amine-belkacem/eurosat-onboard-transfer) (checkpoint `cnn_scratch_pct100_seed0.pt`, 98.69 % FP32 test accuracy on 4,050 tiles). Its int8 version was produced there by ONNX Runtime static quantization (QDQ, weights int8 per channel, activations uint8 per tensor). Provenance and SHA-256 are in [`models/manifest.json`](../models/manifest.json).

Four VGG-style blocks of two 3x3 convolutions, each block ending with a 2x2 max pool, then global average pooling and a 256 -> 10 linear layer. MAC count, worked out by hand (positions x kernel inputs x output channels):

| Block | Resolution | Convolutions | MACs |
|---|---|---|---|
| 1 | 64x64 | 3->32, 32->32 | 4096·27·32 = 3,538,944 ; 4096·288·32 = 37,748,736 |
| 2 | 32x32 | 32->64, 64->64 | 1024·288·64 = 18,874,368 ; 1024·576·64 = 37,748,736 |
| 3 | 16x16 | 64->128, 128->128 | 256·576·128 = 18,874,368 ; 256·1152·128 = 37,748,736 |
| 4 | 8x8 | 128->256, 256->256 | 64·1152·256 = 18,874,368 ; 64·2304·256 = 37,748,736 |
| Head | 1x1 | linear 256->10 | 2,560 |
| **Total** | | | **211,159,552 MACs per tile** |

Conv weights in int8: 1,171,296 bytes. Largest activation: 64·64·32 = 131,072 bytes.

The Pi 5 has four Cortex-A76 cores (Armv8.2-A). They have `SDOT` (four int8 x int8 products summed into each int32 lane, 16 MACs per instruction) but not the i8mm extension (`SMMLA`, `USDOT`). With two NEON pipes, my working assumption for the peak is 2 x 16 = 32 MACs per cycle, so 76.8 GMAC/s per core at 2.4 GHz, or 2.75 ms per tile on one core. This is an assumption: milestone 4 measures the real peak with a micro-benchmark before I compare anything against it.

## Requirements

| ID | Requirement | Pass criterion |
|---|---|---|
| E1 | Scalar C engine matches the Python integer reference | 0 differing bytes, layer by layer and on the logits, on all 4,050 test tiles |
| E2 | NEON engine matches the scalar engine | 0 differing bytes on the 4,050 tiles and on randomised shapes with channel tails |
| E3 | Quantization costs little accuracy | int8 engine accuracy >= FP32 - 0.5 point, i.e. >= 98.19 % |
| E4 | Consistent with ONNX Runtime int8 (on the Pi) | Same top-1 class on >= 99.5 % of tiles; logit difference histogram in LSB published |
| E5 | NEON gain over truly scalar C, 1 core | Measured and published; target >= 10x |
| E6 | Against ONNX Runtime int8 | NEON 1 thread p50 <= 1.5x ORT int8 1 thread (stretch: faster). Same comparison at 4 threads |
| E7 | Efficiency | Fraction of the measured SDOT peak reached by each layer, published; target >= 30 % on the 3x3 convolutions |
| E8 | Memory | No heap allocation during inference (checked by a test); arena size published; peak RSS of the engine process <= 10 MB, compared with ORT and PyTorch |
| E9 | Reproducibility | Every number comes from a script in this repository, under the protocol below; rejected runs are kept with their reason |
| E10 (optional) | Energy | Joules per inference, only with a USB-C power logger or my current-profiler HAT; otherwise left out |

E5 to E7 are estimates made before measuring anything. If I miss one, the README says so and says why.

## Architecture

```
 PC, offline (Python)                                   Raspberry Pi 5, online (C)
 --------------------                                   --------------------------
 models/cnn_scratch_int8.onnx (QDQ)
        |
        v
 extract.py  reads int8 weights, scales, zero-points
             uint8 activations -> int8 (subtract 128, exact)
             folds zp_x * sum(w) into the int32 bias
             M = s_x*s_w/s_y -> (M0 in Q31, shift) per channel
        |
        v
 model.tq    versioned header + CRC-32,          --->   loader   checks version and CRC
             weights pre-packed NHWC for SDOT                |
        |                                                    v
        v                                               planner  one static arena, ping-pong buffers
 golden.py   NumPy int32 reference                           |
        |                                                    v
        v                                               fused graph:
 per-layer test vectors                    --->         [Conv+ReLU+requant] x2 -> MaxPool  (x4)
                                                        -> GAP + requant -> Linear -> int32 logits
                                                             |
                                                    kernels: scalar | NEON (SDOT, SMULL/SRSHL)
                                                             + persistent thread pool
                                                             v
                                                        C benchmark + ctypes binding (Python)
```

Compared configurations: PyTorch FP32, ONNX Runtime FP32, ONNX Runtime int8, my engine in scalar C, my engine with NEON.

## Design choices

| Topic | Choice | Rejected, and why |
|---|---|---|
| Quantization parameters | Reuse the scales and zero-points of the ONNX int8 model | My own PTQ would mix two effects. With identical scales, any gap with ORT comes from the arithmetic alone |
| Activation type | Signed int8: ORT's uint8 minus 128, which is exact | `UDOT` would need the weights shifted to unsigned; `USDOT` (signed x unsigned) is i8mm, absent on the A76 |
| Zero-point | `zp_x * sum(w)` folded into the bias at load time; **padding uses zp_x, not 0** | Subtracting zp_x inside every MAC is slow. Padding with 0 is the classic bug, and a test exists only to catch it |
| Requantization | Integer only: Q31 multiplier, 64-bit product, **one** rounding shift (ties up). *Changed in M1, see below* | Float requantization would also be exact, but an integer-only pipeline carries over unchanged to a microcontroller without FPU or to VHDL. The two-step `SQRDMULH` + rounding shift was my first plan; it rounds twice |
| Max pool | Directly on int8 conv output, ReLU and requantization after it | Dequantization and ReLU are both non-decreasing, so max commutes with them |
| Layout | NHWC | `SDOT` wants four consecutive bytes along the reduction axis, which is the channel axis |
| Convolution | im2col + GEMM first, then implicit GEMM as a measured optimisation | Winograd grows values in its transforms, overflows int8 and breaks bit-exactness |
| Scalar baseline | Built with `-O2 -fno-tree-vectorize`; the `-O3` auto-vectorised build is reported separately | Otherwise gcc already vectorises part of the "scalar" code and the NEON gain is meaningless |
| NEON code | Intrinsics (`arm_neon.h`), generated assembly checked with `objdump` | Hand-written assembly is a last resort |
| Language and build | C11, CMake, ctest | C++ or Rust add nothing here and sit further from the registers |
| Threads | Persistent pthread pool, split over output channels | Spawning threads per inference costs about as much as the inference |
| Memory | One arena allocated once, buffer plan computed at load time | Per-layer `malloc` gives unstable latency and a harder-to-explain RSS |

## Changes after milestone 1

I wrote the sections above before opening the ONNX graph. Reading it, and
measuring, changed three things. The requirements and pass criteria did not
change.

1. **Every conv output is quantized twice.** The QDQ graph quantizes the conv
   output (with a non-zero zero-point, since it can be negative), then
   quantizes again after ReLU, or after ReLU and max pooling, with another
   scale. So "Conv + ReLU + requant" is two integer requantizations, not one.
   The engine may still do both in registers without writing the middle
   tensor, but it has to do both roundings to match the reference. The op list
   is in `tools/tinyq/ops.py` and comes out of `tools/tinyq/extract.py`.
2. **Single rounding instead of SQRDMULH + shift.** With M = 0.25 and x = 5,
   the two-step version gives 2, while 1.25 rounds to 1. The error can reach
   0.75 LSB on small multipliers (the ReLU and GAP steps have multipliers
   between 0.2 and 2). The reference now computes (x * m0 + 2^(s-1)) >> s
   with a 64-bit product. NEON can do the same with `SMULL` and a 64-bit
   `SRSHL`; requantization is a handful of instructions per output against
   288 to 2,304 MACs, so the extra cost should not show.
3. **"ONNX Runtime int8" is not one thing.** On my x86 PC (AVX2, no VNNI),
   ORT's optimised `QLinearConv` adds pairs of u8 x s8 products with
   `VPMADDUBSW`, which saturates at int16. My reference with that saturation
   added matches ORT's optimised output bit for bit; without it, ORT with
   graph optimisations off matches my reference within 1 LSB. The ARM build
   on the Pi uses different kernels, so E4 is judged there, in milestone 3.

## Changes after milestone 2

4. **The scalar engine uses a direct convolution, not im2col + GEMM.** For
   plain C, the direct 7-loop version is the most readable reference and
   needs no extra buffer: the arena is just two 131,072-byte ping-pong
   buffers (262,144 bytes). im2col + GEMM, then implicit GEMM, arrive with
   the NEON kernels (M4, M5), where the data layout is what matters.
5. **Layer-by-layer checks use CRC-32 on the full test set.** Comparing all
   22 op outputs of 4,050 tiles byte for byte would mean writing about
   2.4 GB. `tq_run` writes the CRC-32 of each op output instead, and
   `scripts/check_bitexact.py` computes the same CRCs from the reference.
   Byte-for-byte comparison is still done on the first tiles in CI
   (`test_vectors`).

## Changes after milestone 3

6. **E4 is met on the Pi, and the x86 surprise does not carry over.** With
   its default optimisations, ONNX Runtime 1.32.0 on the Cortex-A76 gives the
   same top-1 as my reference on 4,050 / 4,050 tiles, and 99.96 % of the
   int8 logits are identical (15 of 40,500 off by 1 LSB). The 50-LSB gaps of
   the x86 PC came from `VPMADDUBSW` saturation, which the ARM kernels do not
   have. Both builds of my engine are bit-exact on the Pi as well.
7. **Peak memory comes from `VmHWM`, not `getrusage`** (see the protocol
   below): the first quick run on the Pi reported 83.6 MB for the C engine,
   which was its Python parent's peak. Measured properly, it is 3.6 MB.
8. **PyTorch on the Pi comes from the CPU-only index** (`torch==2.15.0+cpu`).
   The aarch64 wheel on PyPI now pulls in several GB of NVIDIA CUDA
   libraries, useless on a Pi and impossible to download over a phone
   connection.
9. **What the targets now mean in numbers.** ONNX Runtime int8 runs one tile
   in 5.25 ms on one core (40.2 GMAC/s). E6 (NEON at most 1.5x slower)
   therefore asks for <= 7.9 ms, about 27 GMAC/s. E5 (>= 10x over the scalar
   153.1 ms) asks for <= 15.3 ms. gcc -O3 already reaches 36.9 ms (4.2x) by
   auto-vectorising the scalar code, so the hand-written kernels have to beat
   the compiler by about 5x, not just exist.

## Changes after milestone 4

10. **The NEON convolution is im2col + a 4 x 16 SDOT micro-kernel.** For 4
    output pixels, im2col copies the 9 x Cin input values of each into a row
    (padding taps get zp_in, as in the scalar kernel), zero-padded to a
    multiple of 16. The micro-kernel keeps 4 pixels x 16 output channels in
    16 int32x4 accumulators and uses SDOT by element: 4 weight registers
    (4 channels x 4 k each) times one 4-byte lane of a pixel's input. Weights
    and requantization constants are re-laid out once, in `tq_engine_init`,
    inside the arena, which grows from 256 KiB to 1.40 MiB in the NEON build.
    Inference still never allocates.
11. **The peak is measured, not assumed.** `apps/sdot_peak.c` measures
    76.77 GMAC/s on one core: 2 SDOT per cycle x 16 MACs x 2.4 GHz, exactly
    the figure I had assumed. A single dependent chain runs at half that
    (one SDOT per cycle), so two independent accumulators are enough to
    saturate the core; the micro-kernel has 16.
12. **Where the targets stand.** E5: 34.8x over the scalar build (target
    10x). E6 at 1 thread: 4.41 ms against 5.23 ms for ONNX Runtime int8,
    1.19x faster, so the stretch goal is met; the 4-thread comparison waits
    for milestone 6. E7: 7 of the 8 convolutions run at 57 to 91 % of the
    peak, but the first one (Cin = 3) only reaches 9 %. It does 1.7 % of
    the MACs and takes 11 % of the time: K = 27 is padded to 32, and im2col
    and requantization cost as much as the SDOTs when there are only 27
    MACs per output. That layer, and the separate ReLU-requant passes (7 %
    of the time), are what milestone 5 works on.

## Changes after milestone 5

13. **ReLU-requant is a table, not fused into the convolution.** I had
    planned to fuse it into the conv that feeds it. That would have removed
    the conv's output from the op list, and with it the layer-by-layer
    check of that output. ReLU-requant has only 256 possible inputs, so the
    engine builds a 256-byte table per op at init, with the scalar
    `tq_requant` (bit-exact by construction), and applies it with four
    `TBL`/`TBX` lookups per 16 bytes. The 7 passes went from 0.32 to
    0.11 ms and every op output can still be checked.
14. **Implicit GEMM when Cin is a multiple of 16** (every conv but the
    first). For each of the 9 taps, each pixel gets a pointer straight into
    the NHWC input, or into a row of zp_in outside the image. Nothing is
    copied. The first conv keeps im2col, now copying the 3 taps of a kernel
    row as one contiguous run.
15. **Requantization in two 32-bit instructions when shift >= 32.** With
    P = acc x m0 and e = shift - 31, `SQDMULH` gives hi = floor(P / 2^31),
    and floor((P + 2^(shift-1)) / 2^shift) = (hi + 2^(e-1)) >> e, because
    the discarded low part of P, below 2^31, can never push
    hi + 2^(e-1) past the next multiple of 2^e. That is `SRSHL` by -e. One
    rounding, as in the reference (`SQRDMULH` would round twice, and the
    test that injects it fails on 5 x 0.25 = 1.25 -> 2). Every conv of this
    model has shifts of 39 to 44; a block of 16 channels with any shift
    below 32 keeps the 64-bit path. Block headers grow from 384 to 512
    bytes.
16. **Where the targets stand.** 3.58 ms per tile on one core, 59.0 GMAC/s,
    76.8 % of the measured peak for the whole network. E5: 42.7x. E6 at
    1 thread: 1.46x faster than ONNX Runtime int8 (5.21 ms). E7: still 7 of
    8; the first conv went from 9 to 20 % of the peak and from 0.49 to
    0.23 ms, but with 27 MACs per output its im2col and requantization still
    cost more than its `SDOT`s. ONNX Runtime at 4 threads (2.34 ms) was the
    next target: milestone 6.

## Changes after milestone 6

17. **A thread pool created once, at load time.** `tq_pool_create(n)`
    starts n - 1 workers (n <= 4); `tq_engine_set_pool` attaches it. For
    each conv and each ReLU-requant, the caller publishes the job (function,
    argument, `pending = n - 1`) and bumps a generation counter, runs part 0
    itself, then spins until `pending` is 0 (acquire; each worker decrements
    it with release). Workers spin on the generation with `yield` for up to
    200,000 rounds, then sleep on a condition variable; a `sleepers` counter,
    read after the generation bump (both seq_cst), tells the caller whether
    a broadcast is needed. `pool.c` holds only this inference path and
    allocates nothing; `pool_create.c` (threads, calloc) stays out of the
    core library, like `file_io.c`. The other ops (input table, max pool,
    GAP, linear) stay on the calling thread.
18. **The split cannot change the bytes.** A conv is cut on blocks of 4
    output pixels (the micro-kernel's unit) and a ReLU-requant on 16-byte
    chunks, in contiguous ranges. Each pixel is computed by the same code
    with the same accumulators whatever the thread count, and each thread
    has its own im2col scratch in the arena (4 x the single-thread size,
    set aside at init). The layer-by-layer test checks it anyway, without a
    pool and with 1 to 4 threads.
19. **One race fixed before the first run.** A worker that started after the
    first job was published used to take the current generation as already
    seen and skip it, so the caller waited forever. Workers now start from
    generation 0. CI gained a ThreadSanitizer job (with
    `vm.mmap_rnd_bits=28`, which TSan needs on the Ubuntu 24.04 runners).
20. **Where the targets stand.** 0.96 ms per tile with 4 threads, 3.65x the
    single-thread time (3.51 ms), 220 GMAC/s or 72 % of four times the
    single-core peak. E6 at 4 threads: 2.4x faster than ONNX Runtime int8
    (2.32 ms). Still bit-exact on the 4,050 tiles, with 1 and 4 threads.
    The losses: the 8x8 convs have only 16 pixel blocks (3.3 to 3.6x), the
    short ReLU passes (2.3 to 3.9x), and the ops left on one thread
    (0.038 ms, 4 %), of which the max pools run twice slower than at
    1 thread because their input sits in the other cores' caches.

## Final status (milestone 7)

All numbers from the single final session on the Pi, [`results/pi/m7/`](../results/pi/m7/).

| ID | Result | Met? |
|---|---|---|
| E1 | Scalar builds (-O2 -fno-tree-vectorize and -O3): 89,100 / 89,100 op outputs identical on the 4,050 tiles | yes |
| E2 | NEON build, 1 and 4 threads: 89,100 / 89,100 on the 4,050 tiles; 539 random shapes x 2 in `test_kernels_neon` | yes |
| E3 | 98.42 % against 98.69 % in FP32: 0.27 point | yes |
| E4 | Same top-1 as ONNX Runtime int8 on 4,050 / 4,050 tiles | yes |
| E5 | 42.3x over truly scalar C on one core (148.38 to 3.51 ms) | yes (target 10x) |
| E6 | 1 thread: 1.49x faster than ORT int8 (5.22 ms). 4 threads: 2.4x faster (2.33 to 0.96 ms) | yes, stretch included |
| E7 | 7 of 8 convolutions at 77 to 93 % of the measured peak; the first one (Cin = 3, 27 MACs per output) at 20 % | 7 / 8 |
| E8 | No allocation in inference (`nm` test); arena 1,467,136 bytes with NEON; peak RSS 4.8 MB against 71 MB (ORT) and 259 MB (PyTorch) | yes |
| E9 | Every figure and table drawn from JSON written by the scripts; 54 / 54 runs valid in the final session | yes |
| E10 | Not measured: no power logger yet | left out |

E7 is the one target I missed, on one layer. With 3 input channels, each output needs only 27 multiply-accumulates, so building the im2col row and requantizing cost more than the arithmetic itself. That layer does 1.7 % of the work and takes 6.5 % of the single-thread time.

## Measurement protocol (Pi 5)

- CPU governor `performance`, active cooler.
- Batch 1, real test tiles.
- 20 untimed warm-up inferences, then 1,000 timed ones with `clock_gettime(CLOCK_MONOTONIC)`.
- 3 independent processes per configuration; I report the median of the p50 and p95 values and their spread.
- 1 thread and 4 threads.
- CPU temperature and clock logged; a run is rejected above 80 °C or if throttling is reported.
- Peak RSS from `VmHWM` in `/proc/self/status`, for C and Python alike. (`getrusage` was the first choice, but on Linux `ru_maxrss` survives `exec()`, so a C benchmark started from Python reported the Python parent's peak: 83.6 MB instead of its own, seen in the first quick run on the Pi.)
- Python call overhead (ORT, PyTorch, ctypes) measured on an empty call and published.
- No timing in CI: CI only checks correctness.

## Test plan

1. Kernel unit tests with expected values worked out by hand in the comments: 3x3 convolution on small cases (including padding with zp != 0), requantization (negative ties, saturation to -128/127, zero and maximum shift), max pool, GAP, linear.
2. Layer by layer against `golden.py`, on random tensors and on real tiles.
3. End to end on the 4,050 test tiles, byte for byte.
4. NEON against scalar on randomised shapes, especially channel counts that are not multiples of 16 (the first convolution has K = 27).
5. Against ONNX Runtime: top-1 agreement and logit difference histogram.
6. ASan and UBSan builds on x86 in CI.
7. Every new test is first run once with a deliberately wrong expected value to check that it can fail.
8. GitHub Actions: x86 build and tests, aarch64 cross-build with tests run under QEMU.

## Limits I accept from the start

- The engine runs this graph and nothing else. It is not a general ONNX runtime.
- The ORT comparison is against the pip build (MLAS kernels) at the version recorded with each result.
- The Pi was first reached by USB stick only; from milestone 3 on, the code goes over SSH and every result comes back as a tar archive written by the scripts.
