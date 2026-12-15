# int8-neon-inference-pi5

[![tests](https://github.com/amine-belkacem/int8-neon-inference-pi5/actions/workflows/tests.yml/badge.svg)](https://github.com/amine-belkacem/int8-neon-inference-pi5/actions/workflows/tests.yml)

Most people deploy a quantized network through a black box: export to ONNX or TFLite, call `run()`, read a latency. I wanted to know what actually happens inside. So I wrote my own int8 inference engine in C for a small EuroSAT land-use CNN, rewrote its hot loop with ARM NEON (`SDOT`), spread it over the four cores, and measured it on a Raspberry Pi 5 against PyTorch FP32 and ONNX Runtime FP32/int8.

The rule I set myself: the engine has to give **the same bytes** as an integer reference model, layer by layer, on every test tile. Speed only counts once that holds.

## Result

![Latency, memory and accuracy of every runtime on the Raspberry Pi 5](figures/m7_pareto_pi.png)

On the Raspberry Pi 5 (Cortex-A76 at 2.4 GHz), the engine classifies a 64x64 tile in **0.96 ms on four cores, 2.4x faster than ONNX Runtime int8** (2.33 ms), with **4.8 MB** of process memory against 71 MB. On one core it takes 3.51 ms, 1.49x faster than ONNX Runtime int8. Its 22 integer ops give the reference bytes on all 4,050 test tiles, in every build and with 1 or 4 threads, so its accuracy is exactly that of the int8 model: 98.42 %, 0.27 point below FP32.

Every point of the figure comes from one session on the Pi ([`results/pi/m7/m7_summary.json`](results/pi/m7/m7_summary.json)): governor `performance`, batch 1, real test tiles, 3 interleaved processes x 1,000 runs per configuration after 20 warm-up runs. All 54 runs were valid: the clock stayed at 2.4 GHz, the CPU under 64 °C, no throttling.

| Runtime | Threads | p50 (ms) | GMAC/s | Peak memory | Top-1 accuracy |
|---|---|---|---|---|---|
| **my engine, NEON + SDOT** | **4** | **0.96** | **219.5** | **4.8 MB** | **98.42 %** |
| my engine, NEON + SDOT | 1 | 3.51 | 60.2 | 4.8 MB | 98.42 % |
| ONNX Runtime 1.32 int8 | 4 | 2.33 | 90.8 | 71 MB | 98.42 % |
| ONNX Runtime 1.32 int8 | 1 | 5.22 | 40.5 | 71 MB | 98.42 % |
| ONNX Runtime 1.32 FP32 | 4 | 4.79 | 44.1 | 71 MB | 98.69 % |
| PyTorch 2.15 FP32 | 4 | 10.51 | 20.1 | 259 MB | 98.69 % |
| my engine, gcc -O3 (auto-vectorised C) | 1 | 35.94 | 5.9 | 3.7 MB | 98.42 % |
| my engine, scalar C (-O2 -fno-tree-vectorize) | 1 | 148.38 | 1.4 | 3.6 MB | 98.42 % |

The 2-thread rows and the Python call overheads are in the JSON. GMAC/s is 211,159,552 multiply-accumulates per tile divided by the p50. Memory is the peak resident set (`VmHWM`) of the whole process, Python interpreter included for ONNX Runtime and PyTorch. Accuracy comes from [`m7_accuracy.json`](results/pi/m7/m7_accuracy.json) for the Python runtimes and from the bit-exactness checks ([`m7_bitexact_*.json`](results/pi/m7/)) for the engine.

What I take from it:

- **On latency and memory together, only my engine is on the Pareto front.** The front is the NEON build at 4 and 3 threads, then the two scalar builds, which use 1.2 MB less (no re-laid-out weights) and only make sense if speed does not matter. ONNX Runtime and PyTorch are dominated, mostly because of the 70 to 260 MB the Python process and the runtime bring with them.
- **On accuracy, int8 costs 0.27 point.** ONNX Runtime FP32 at 4 threads (4.79 ms, 98.69 %) is the only other point on the accuracy-latency front. Whether 0.27 point is worth a 5x speed-up depends on the application; on this dataset it is 11 tiles out of 4,050.
- **The gains came in steps, each measured:** 148 ms for the readable scalar C, 36 ms when gcc vectorises it, 4.41 ms with a hand-written `SDOT` micro-kernel, 3.58 ms after removing the work around the `SDOT`s, 0.96 ms on four cores. The milestones below tell how, newest first.
- **Bit-exactness was what made the speed-ups safe.** Every change was first checked layer by layer against the reference, and every new test was first run against a deliberately broken version of the code to check that it fails.

## Milestone 6: the four cores

![Latency against threads, and per-op speed-up from 1 to 4 threads](figures/m6_threads_pi.png)

A pool of threads is created once, when the model is loaded (`tq_pool_create`). For each convolution and each ReLU-requant, the calling thread splits the output into contiguous ranges, wakes the others, does its own range and waits for the rest. Each convolution is cut on blocks of 4 pixels, the unit of the micro-kernel, so a pixel is always computed by the same code with the same accumulators, whatever the number of threads. The bytes cannot depend on it, and the test checks that anyway. Each thread has its own scratch buffer in the arena, set aside at init: inference still never allocates (`pool.c` is in the core library that the `nm` test checks; creating the threads lives in `pool_create.c`, next to file loading).

Waking threads costs more than some of the small layers take. So between two ops the workers spin for a while (with `yield`), and only fall asleep on a condition variable when nothing comes. One race needed care: a worker that started late could find the first job already published, take it for an old one and skip it, and the caller would then wait forever for its part. Every worker now starts from generation 0, so it always takes the job in progress. A ThreadSanitizer build runs the tests in CI.

Results on the Pi, same protocol (3 interleaved processes x 1,000 runs, governor `performance`), from [`results/pi/m6/m6_summary.json`](results/pi/m6/m6_summary.json). All 30 runs are valid, at 2.4 GHz throughout and 57 °C at most:

| Runtime | 1 thread | 2 threads | 3 threads | 4 threads | Peak memory |
|---|---|---|---|---|---|
| **my engine, NEON + SDOT** | **3.51 ms** | **1.80 ms** | **1.27 ms** | **0.96 ms** | **4.8 MB** |
| speed-up over 1 thread | | 1.95x | 2.76x | 3.65x | |
| ONNX Runtime 1.32 int8 | 5.16 ms | 3.22 ms | | 2.32 ms | 71 MB |

- **E6 at 4 threads: 2.4x faster** than ONNX Runtime int8 (2.32 to 0.96 ms). At 4 threads the engine does 220 GMAC/s, 72 % of four times the single-core `SDOT` peak.
- **Bit-exact with 1 and 4 threads**: 89,100 / 89,100 op outputs on the 4,050 test tiles, both times ([`m6_bitexact_neon_t1.json`](results/pi/m6/m6_bitexact_neon_t1.json), [`m6_bitexact_neon_t4.json`](results/pi/m6/m6_bitexact_neon_t4.json)). `test_vectors` now runs the layer-by-layer check without a pool and then with 1, 2, 3 and 4 threads. Dropping the last block of 4 pixels from the split on purpose makes it fail on op 1 at byte 130,944, which is exactly where the last block starts (64 x 64 x 32 - 4 x 32).
- **Where the missing 9 % go.** The big convolutions scale by 3.9 to 4.0. The last ones, on 8x8 maps, only have 16 blocks of 4 pixels, 4 per thread, and the hand-off costs more there (3.3 to 3.6x). The ReLU-requant passes are short (a few microseconds) and scale by 2.3 to 3.9. The ops I left on one thread (input table, max pool, GAP, linear) take 0.038 ms, 4 % of the total. The max pools even get twice slower with 4 threads (0.0074 to 0.0153 ms in all): their input was just written by the other cores, so it sits in the other cores' caches.

## Milestone 5: removing the waste around the SDOTs

![Per-layer efficiency and time breakdown, milestone 4 against 5](figures/m5_neon_pi.png)

The per-op profile of milestone 4 showed where the core was not doing multiply-accumulates. Three changes, each checked bit for bit before being measured:

- **ReLU-requant became a lookup table.** I had planned to fuse it into the convolution before it, but that would have made the convolution's output disappear from the op list, and with it the layer-by-layer check. ReLU-requant only ever sees 256 possible int8 inputs, so the engine computes its 256 outputs once at init with the scalar code, and then applies the table with NEON `TBL`, 16 bytes per lookup. The 7 passes went from 0.32 to 0.11 ms.
- **Implicit GEMM.** For every convolution whose input has a multiple of 16 channels (all but the first), the micro-kernel now reads the input in place: one pointer per pixel and tap, into the NHWC tensor or into a row of zero-points outside the image. The im2col copy is gone. The second convolution went from 57 to 75 % of the peak.
- **Requantization in 2 instructions instead of 7.** For shift >= 32 (all of them in this model: 39 to 44), `SQDMULH` followed by a rounding shift `SRSHL` gives exactly the single-rounded result of the reference. The proof is short: the bits `SQDMULH` drops are below 2^31 and can never carry the rounded sum past the next multiple of 2^e ([`docs/SPEC.md`](docs/SPEC.md#changes-after-milestone-5)). Its cousin `SQRDMULH`, the one gemmlowp and TensorFlow Lite build their requantization on, rounds twice; swapping it in on purpose makes the hand-computed test print `obtenu=2 attendu=1` on 5 x 0.25, and the layer-by-layer test fail on op 1.

Results on the Pi, same protocol as before, from [`results/pi/m5/m5_summary.json`](results/pi/m5/m5_summary.json) (all 18 runs valid, under 56 °C, the engine's three repetitions within 0.05 %):

| Runtime, 1 thread unless stated | p50 (ms) | GMAC/s | % of the SDOT peak | Peak memory |
|---|---|---|---|---|
| my engine, scalar C (-O2 -fno-tree-vectorize) | 153.11 | 1.4 | 1.8 % | 3.6 MB |
| my engine, gcc -O3 | 34.29 | 6.2 | 8.0 % | 3.6 MB |
| my engine, NEON, milestone 4 | 4.41 | 47.9 | 62.4 % | 4.8 MB |
| **my engine, NEON, milestone 5** | **3.58** | **59.0** | **76.8 %** | **4.8 MB** |
| ONNX Runtime 1.32 int8 | 5.21 | 40.5 | 52.8 % | 71 MB |
| ONNX Runtime 1.32 int8, 4 threads | 2.34 | 90.3 | | 71 MB |

- **E5: 42.7x** over the scalar build (target 10x), 9.6x over what gcc -O3 does alone.
- **E6, 1 thread: 1.46x faster** than ONNX Runtime int8. At 4 threads ONNX Runtime was still ahead; milestone 6 deals with that.
- **E7: still 7 of 8.** The convolutions from the second on run at 75 to 91 % of the peak. The first one doubled, from 9 to 20 %, and halved its time (0.49 to 0.23 ms), but with only 27 MACs per output its im2col and requantization still cost more than its `SDOT`s. Making the bytes contiguous with fixed-size copies instead of `memcpy` calls brought almost nothing (0.289 to 0.276 ms in a quick test), which is how I found that the requantization, not the copy, was the bottleneck there.
- **Still bit-exact**: 89,100 / 89,100 op outputs on the 4,050 test tiles ([`results/pi/m5/m5_bitexact_neon.json`](results/pi/m5/m5_bitexact_neon.json)). `test_kernels_neon` now runs 539 random convolution shapes twice, once with shifts that mix both requantization paths and once with every block on the fast one, plus all 256 inputs of a ReLU table. Three deliberate bugs, one per change (padding the implicit GEMM with 0, a wrong offset in the `TBL` lookup, `SQRDMULH`), each fail it and point the layer-by-layer test at the first layer that uses the broken code.

## Milestone 4: NEON and SDOT

![NEON latency and per-layer efficiency on the Raspberry Pi 5](figures/m4_neon_pi.png)

### The ceiling first

Before writing a kernel I measured what one core can do. [`apps/sdot_peak.c`](apps/sdot_peak.c) runs 1 to 24 independent chains of `SDOT` (16 int8 multiply-accumulates each) in inline assembly, pinned to one core: **76.77 GMAC/s**, that is 2 `SDOT` per cycle at 2.4 GHz. One dependent chain gets exactly half, two are enough to saturate, and the by-element form the kernel uses runs as fast as the plain one ([`results/pi/m4/m4_sdot_peak.json`](results/pi/m4/m4_sdot_peak.json)). Every efficiency figure below is against this measured number.

### The kernel

[`engine/src/kernels_neon.c`](engine/src/kernels_neon.c), selected at build time with `-DTQ_KERNELS=neon`:

- **im2col, 4 pixels at a time.** For 4 neighbouring output pixels, the 9 x Cin input values each one needs are copied into a row, in the same order as the weights. Taps outside the image get the input zero-point, like in the scalar kernel.
- **A 4 x 16 micro-kernel.** 16 accumulator registers hold 4 pixels x 16 output channels. One `SDOT` by element multiplies 4 channels x 4 weights by 4 input bytes taken from one lane of a pixel's register. Every 16 values of k: 4 input loads, 16 weight loads, 64 `SDOT`.
- **Weights re-laid out once.** `tq_engine_init` writes them, with the per-channel requantization constants, inside the arena in the exact order the micro-kernel reads them. The arena grows to 1.40 MiB, and inference still never calls the allocator.
- **Requantization in NEON, same rounding as the reference.** A 64-bit multiply-add of the rounding constant (`SMLAL`), an arithmetic shift by `-shift` (`SSHL`, which floors), then saturating narrowings to int8. ReLU-requant and max-pooling are vectorised too.

### Results

On the Pi, from [`results/pi/m4/m4_summary.json`](results/pi/m4/m4_summary.json). Same protocol as milestone 3 (2.4 GHz locked, 3 interleaved processes x 1,000 runs, all 18 valid, under 57 °C), with the baselines measured again in the same session:

| Runtime, 1 thread unless stated | p50 (ms) | GMAC/s | % of the SDOT peak | Peak memory |
|---|---|---|---|---|
| my engine, scalar C (-O2 -fno-tree-vectorize) | 153.29 | 1.4 | 1.8 % | 3.6 MB |
| my engine, gcc -O3 | 34.31 | 6.2 | 8.0 % | 3.6 MB |
| **my engine, NEON + SDOT** | **4.41** | **47.9** | **62.4 %** | **4.8 MB** |
| my engine, NEON, called from Python (ctypes) | 4.41 | 47.8 | | 36 MB |
| ONNX Runtime 1.32 int8 | 5.23 | 40.3 | 52.5 % | 71 MB |
| ONNX Runtime 1.32 int8, 4 threads | 2.31 | 91.2 | | 71 MB |

- **E5 (NEON over truly scalar C, target 10x): 34.8x.** Against what gcc gets on its own with -O3, 7.8x.
- **E6 (at most 1.5x slower than ONNX Runtime int8 on one core, stretch: faster): 1.19x faster.** At 4 threads ONNX Runtime is still ahead (2.31 ms); multithreading is milestone 6.
- **E7 (each 3x3 convolution at 30 % of the peak or more): 7 of 8.** From the second convolution on, the layers reach 57 to 91 % of the peak, the deeper the better (more MACs per input byte). The first one, with 3 input channels, reaches 9 %: there are only 27 MACs per output, so im2col and requantization cost as much as the `SDOT`s. It does 1.7 % of the work and takes 11 % of the time. That layer, and the separate ReLU-requant passes (7 % of the time), are the targets of milestone 5.
- The repetitions of my engine agree within 0.1 %. The -O3 build ran at 34.31 ms here against 36.87 ms in milestone 3, with the same scalar kernel source; I take the 7 % as the run-to-run uncertainty of comparing builds across sessions, which is why each milestone measures its baselines again.
- **Still bit-exact.** The NEON build gives the reference bytes on all 22 ops of all 4,050 test tiles, on the Pi ([`results/pi/m4/m4_bitexact_neon.json`](results/pi/m4/m4_bitexact_neon.json)), and on the first 8 tiles under QEMU in CI.

### How the NEON kernels are tested

`test_kernels_neon` runs the hand-computed cases of the scalar kernels through the NEON ones, checks the weight re-layout byte by byte on a case written out by hand, then compares NEON and scalar on 490 random convolution shapes (odd channel counts, Cout not a multiple of 16, pixel counts not a multiple of 4, shifts from 1 to 62, random zero-points), plus random ReLU-requant and max-pool inputs. To check the test, I gave one of the 16 accumulators the wrong lane: the random shapes failed, and the layer-by-layer test pointed at op 1, byte 108, which is pixel 3, channel 12, exactly the corrupted accumulator.

## Milestone 3: first measurements on the Raspberry Pi 5

![Latency and memory on the Raspberry Pi 5](figures/m3_latency_memory_pi.png)

Every number below comes from [`results/pi/m3_summary.json`](results/pi/m3_summary.json) (one JSON per process in [`results/pi/bench/`](results/pi/bench/)). Raspberry Pi 5, 16 GB, active cooler, Cortex-A76 locked at 2.4 GHz (governor `performance`). Batch 1, real test tiles, 20 warm-up and 1,000 timed inferences per process, 3 processes per configuration, interleaved. All 30 runs were valid: the clock never moved, the CPU stayed under 64 °C, and the firmware reported no throttling.

| Runtime | Threads | p50 (ms) | p95 (ms) | GMAC/s | Peak memory |
|---|---|---|---|---|---|
| PyTorch 2.15 FP32 | 1 | 12.83 | 13.08 | 16.5 | 258 MB |
| PyTorch 2.15 FP32 | 4 | 10.76 | 11.06 | 19.6 | 259 MB |
| ONNX Runtime 1.32 FP32 | 1 | 15.21 | 15.28 | 13.9 | 72 MB |
| ONNX Runtime 1.32 FP32 | 4 | 4.96 | 5.13 | 42.6 | 71 MB |
| ONNX Runtime 1.32 int8 | 1 | **5.25** | 6.16 | 40.2 | 71 MB |
| ONNX Runtime 1.32 int8 | 4 | **2.37** | 3.47 | 89.0 | 71 MB |
| my engine, C, gcc -O3 | 1 | 36.87 | 36.96 | 5.7 | **3.6 MB** |
| my engine, C, scalar (-O2 -fno-tree-vectorize) | 1 | 153.12 | 153.60 | 1.4 | **3.6 MB** |
| my engine, scalar, through ctypes | 1 | 153.25 | 153.47 | 1.4 | 35 MB |

The p50 of the three repetitions stay within 0.3 % of each other for my engine and within 3.5 % for every other row (the widest is PyTorch at 4 threads). GMAC/s is 211,159,552 multiply-accumulates per tile divided by the p50. Memory is the peak resident set (`VmHWM`) of the whole process, so the Python rows include the interpreter and its libraries: an empty Python process with NumPy and ctypes already takes 34 MB.

What I take from it:

- **The scalar engine is where it should be: slow.** 29x behind ONNX Runtime int8 on one core, 7x behind once gcc -O3 auto-vectorises it. This is the baseline the NEON kernels have to beat, and the targets are now concrete numbers (see [`docs/SPEC.md`](docs/SPEC.md#changes-after-milestone-3)): E6 asks for 7.9 ms or less on one core, E5 for 15.3 ms or less.
- **gcc already does 4.2x on its own.** Turning on the vectoriser takes the same C code from 153 to 37 ms. So writing NEON by hand is only worth it if it beats the compiler by a wide margin, and the comparison in milestone 4 will be against both builds.
- **int8 pays off in ONNX Runtime on ARM:** 2.9x faster than FP32 on one core. PyTorch FP32 barely gains from 4 threads (12.8 to 10.8 ms) on such a small network, while ONNX Runtime scales 2.2x (int8) to 3.1x (FP32).
- **The engine's footprint is tiny:** 3.6 MB for the whole process, of which 1.19 MB is the model and 256 KiB the activation arena, against 71 MB for ONNX Runtime and 258 MB for PyTorch.
- **The Python call itself is free at this scale:** an empty call costs 0.6 µs through ctypes, 8 µs through PyTorch and 18 µs through ONNX Runtime, all far below 1 % of an inference. The ctypes and native C rows of my engine are 0.1 % apart.

### Correctness on ARM

- **E1 on the Pi:** both builds give the reference bytes on all 22 ops of all 4,050 tiles (89,100 / 89,100 op outputs, [`results/pi/m3_bitexact_o3.json`](results/pi/m3_bitexact_o3.json), [`results/pi/m3_bitexact_novec.json`](results/pi/m3_bitexact_novec.json)).
- **E4, against ONNX Runtime int8 on the Pi with its default optimisations:** same top-1 class on 4,050 / 4,050 tiles, and 99.96 % of the 40,500 int8 logits identical; the other 15 are 1 LSB off ([`results/pi/m3_accuracy.json`](results/pi/m3_accuracy.json)). On the x86 PC the same comparison gave gaps of up to 50 LSB, from the int16 saturation of `VPMADDUBSW` (milestone 1). The ARM kernels do not saturate, which confirms that diagnosis.
- Accuracy on the Pi is identical to the PC: PyTorch and ONNX Runtime FP32 98.69 %, ONNX Runtime int8 and my engine 98.42 %.

### Two things the first run on the Pi caught

- **My C benchmark reported 83.6 MB** for a program that holds about 2 MB of data (model, arena, 64 test tiles). On Linux, `getrusage(...).ru_maxrss` survives `exec()`, so a benchmark started from Python inherits its parent's peak. It now reads `VmHWM` from `/proc/self/status`, like the Python side, and reports 3.6 MB whether it is started from a shell or from Python.
- **`pip install torch` on the Pi started downloading several GB of CUDA libraries**, which the aarch64 wheel on PyPI now depends on. `requirements-pi.txt` takes the CPU-only build from PyTorch's own index.

## Milestone 2: a scalar C engine, bit-exact

The engine (`engine/`) is plain C11 with no dependency:

- `tq_model_parse()` checks `model.tq` (CRC-32, magic, version, every offset and size, multipliers in range, worst-case accumulator below 2^31, each op's input shape equal to the previous op's output) and builds a table of pointers into the file buffer. Nothing is copied.
- `tq_run()` runs the 22 ops in a static arena of two ping-pong buffers, 262,144 bytes in total (2 x 64 x 64 x 32). Inference never touches the allocator: a ctest runs `nm` on the inference objects and fails if any of them references `malloc`, `free` and friends.
- Kernels are written for reading, not speed: a direct 3x3 convolution in NHWC, one output at a time. Out-of-image taps use the input zero-point, which is the code of the real value 0.

Results on the 4,050 test tiles, from [`results/pc/m2_bitexact_O3.json`](results/pc/m2_bitexact_O3.json) and [`results/pc/m2_bitexact_O2_novec.json`](results/pc/m2_bitexact_O2_novec.json):

| Check | gcc -O3 | gcc -O2 -fno-tree-vectorize |
|---|---|---|
| Op outputs identical to the reference (22 ops x 4,050 tiles) | 89,100 / 89,100 | 89,100 / 89,100 |
| Tiles with identical int8 logits | 4,050 / 4,050 | 4,050 / 4,050 |
| Tiles with identical int32 head accumulators | 4,050 / 4,050 | 4,050 / 4,050 |
| Test accuracy | 98.42 % | 98.42 % |

Requirement E1 is met. Per-layer equality on the full set is checked through the CRC-32 of each op output (`apps/tq_run.c` writes them, `scripts/check_bitexact.py` recomputes them from the reference), because the raw activations would weigh about 2.4 GB. In CI, the first 8 test tiles are also compared byte for byte, layer by layer, on x86, under ASan/UBSan, and on aarch64 under QEMU.

To check the tests themselves, I broke the engine on purpose: replacing the padding value by 0 makes the hand-computed kernel test print `obtenu=30 attendu=18` (30 is the value I had predicted for that bug), and the layer-by-layer test points at op 1, the first convolution, as the first wrong layer. Adding one `malloc` call to `engine.c` fails the allocation check.

## Milestone 1: an integer reference I can trust

![Accuracy and logit agreement with ONNX Runtime](figures/m1_reference_vs_ort.png)

`tools/tinyq/extract.py` reads the int8 ONNX model (QDQ format) and turns it into 22 integer ops. `tools/tinyq/golden.py` runs them in NumPy with nothing but integer arithmetic: int8 activations, int32 accumulators, and a fixed-point requantization `(x * m0 + 2^(s-1)) >> s`. That is the definition the C engine will have to match bit for bit. The same ops are written to `models/cnn_scratch.tq`, the 1.19 MB file the engine will load (format in [`tools/tinyq/blob.py`](tools/tinyq/blob.py)).

Results on the 4,050 test tiles, from [`results/pc/m1_reference.json`](results/pc/m1_reference.json):

| Model | Test accuracy |
|---|---|
| ONNX Runtime, FP32 | 98.69 % (3,997 / 4,050) |
| ONNX Runtime, int8, graph optimisations off | 98.42 % (3,986) |
| ONNX Runtime, int8, default (x86 PC) | 98.40 % (3,985) |
| **My integer reference** | **98.42 % (3,986)** |
| My integer reference, argmax on the int32 head instead of int8 logits | 98.49 % (3,989) |

Quantization costs 0.27 point, inside the 0.5-point budget of the spec (E3).

### Agreement with ONNX Runtime, and the surprise

Against ONNX Runtime with graph optimisations **off**, which evaluates the QDQ graph op by op in float32, my reference predicts the same class on all 4,050 tiles, and 99.90 % of the 40,500 int8 logits are identical. The other 40 are off by exactly 1 LSB: rounding ties (ORT rounds half to even, I round half up) and float32 error close to a tie.

With the **default** optimisations, the picture changed completely: only 73 % of the logits were identical, some off by 50 LSB, and the top-1 class differed on 10 tiles. Dumping the optimised graph showed ORT had fused each DQ -> Conv -> Q into a `QLinearConv`, which is expected. The size of the gap was not.

The cause is the CPU. My PC has an AMD Ryzen 3 7320U: AVX2, but no AVX-VNNI. There, ORT's int8 kernel multiplies uint8 activations by int8 weights with `VPMADDUBSW`, which adds two neighbouring products and **saturates the sum to int16**. 255 x 127 x 2 = 64,770 does not fit in 32,767, so large activations get clipped. When I add that saturation to my reference (`conv3x3_acc_pair_saturated`, diagnostic only), it matches ORT's optimised output on 99.94 % of the logits, with the rest within 3 LSB (rounding again). Accuracy barely moves (98.40 vs 98.42 %), which is probably why nobody notices, but "ONNX Runtime int8" is not a single, well-defined result: it depends on the instruction set underneath.

This is also why the comparison that matters (requirement E4) will be made on the Pi: ARM builds of ORT use different kernels, and that is the platform the engine targets.

### What changed in the plan

Reading the graph and measuring changed three design decisions. They are listed with the reasons in [`docs/SPEC.md`](docs/SPEC.md#changes-after-milestone-1): every conv output is quantized twice (before and after ReLU or pooling), the requantization rounds once instead of twice, and the ORT comparison moves to the Pi.

## Tests

- `ctest`: 8 tests (CRC-32, build info, requantization, every kernel on hand-computed cases, the model loader against corrupted files, layer-by-layer vectors, a smoke run of the benchmark binary, no allocation in inference), plus 2 in the NEON build (`test_kernels_neon`, and a smoke run of `sdot_peak`).
- `pytest`: 59 tests. Each op on hand-sized inputs with the arithmetic in a comment, including the classic bug of padding with 0 instead of the input zero-point (injecting that bug on purpose fails 3 tests, with logits 199 LSB off). The blob is checked for round trip, CRC, alignment and reproducibility. The reference is checked against ORT on 32 real test tiles.
- The layer-by-layer test runs without a thread pool and with 1, 2, 3 and 4 threads, and needs the same bytes every time.
- CI on every push: Python tests, x86 C build plus ASan/UBSan, a ThreadSanitizer build for the thread pool, and aarch64 Cortex-A76 cross-builds (scalar and NEON kernels) run under QEMU.

Every failing check prints `ECHEC <name>: obtenu=<value> attendu=<value>`.

## Reproduce

```bash
pip install -r requirements-dev.txt && pip install -e . --no-deps
python scripts/download_eurosat.py                      # EuroSAT RGB, MD5-checked
python scripts/build_test_tiles.py                      # data/test_tiles.npz
python scripts/extract_model.py                         # models/cnn_scratch.tq
python scripts/eval_reference.py --out results/pc/m1_reference.json
python scripts/plot_m1.py
python -m pytest
python scripts/gen_vectors.py --tiles tests/data/test_tiles_32.npz --out build/vectors.bin
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTQ_VECTORS=$PWD/build/vectors.bin
cmake --build build && ctest --test-dir build
python scripts/check_bitexact.py --runner build/tq_run --out results/pc/m2_bitexact_O3.json
```

The test tiles are decoded once into `data/test_tiles.npz` (SHA-256 `355d91e5...`, recorded in every result) and copied as-is to the Pi, so both machines see the same input bytes whatever their JPEG decoder.

On the Pi, with the repository and `data/test_tiles.npz` copied over, `bash scripts/run_on_pi.sh` builds, tests, checks bit-exactness, measures accuracy and runs the benchmark (about 40 minutes once the Python packages are installed). Details in [`docs/RASPBERRY_PI.md`](docs/RASPBERRY_PI.md). Back on the PC, `python scripts/plot_m3.py` draws the figure from the results. From milestone 4 on, the NEON engine is measured with `bash scripts/run_neon_on_pi.sh --milestone N` (about 15 minutes, CPU governor set to `performance` first), which writes `results/pi/mN/`; `python scripts/plot_m4.py`, `plot_m5.py` and `plot_m6.py` draw the figures. The final comparison is `bash scripts/run_neon_on_pi.sh --milestone 7 --all` (about 1 h 40 on the Pi: accuracy, bit-exactness of all three builds, every runtime at 1, 2 and 4 threads), then `python scripts/plot_m7.py`.

## Limits, and what I would do next

- The engine runs this graph and nothing else: 3x3 convolutions with padding 1, 2x2 max pooling, global average pooling, one linear layer. It is a measurement of what hand-written kernels can do on one network, not a replacement for a general runtime.
- The comparison is against the pip builds of ONNX Runtime 1.32 and PyTorch 2.15, called from Python. Their call overhead is measured and small (18 µs and 8 µs), but their memory includes the interpreter.
- Batch 1 only: the use case is one tile at a time, as it comes off a sensor.
- Next steps I would take: measuring the energy per tile (with a current probe on the Pi's supply), and trying int4 weights with the `SDOT` kernel, which would halve the weight traffic of the deeper layers.

## Model and data

[`models/cnn_scratch_int8.onnx`](models/cnn_scratch_int8.onnx) and its FP32 twin come from my [eurosat-onboard-transfer](https://github.com/amine-belkacem/eurosat-onboard-transfer) project: a 1.2 M-parameter VGG-style CNN trained from scratch on EuroSAT RGB, quantized there with ONNX Runtime static QDQ. SHA-256 and origin commit are in [`models/manifest.json`](models/manifest.json), and a test checks the files against it.

Dataset: [EuroSAT](https://github.com/phelber/EuroSAT) (Helber et al., 2019), MIT license. The test split in [`splits/test.csv`](splits/test.csv) is the one frozen in eurosat-onboard-transfer, and 32 of its tiles are committed in `tests/data/` for CI.

## License

MIT, see [`LICENSE`](LICENSE).
