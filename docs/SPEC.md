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
| E4 | Consistent with ONNX Runtime int8 | Same top-1 class on >= 99.5 % of tiles; logit difference histogram in LSB published |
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
                                                    kernels: scalar | NEON (SDOT, SQRDMULH)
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
| Requantization | Integer only: Q31 multiplier and rounding right shift (gemmlowp / TFLite style) | Float requantization would also be exact, but an integer-only pipeline carries over unchanged to a microcontroller without FPU or to VHDL, and NEON has the exact instructions (`SQRDMULH`, `SRSHL`) |
| Max pool | Directly on int8, no requantization | Requantization is monotonic, so max commutes with it |
| Layout | NHWC | `SDOT` wants four consecutive bytes along the reduction axis, which is the channel axis |
| Convolution | im2col + GEMM first, then implicit GEMM as a measured optimisation | Winograd grows values in its transforms, overflows int8 and breaks bit-exactness |
| Scalar baseline | Built with `-O2 -fno-tree-vectorize`; the `-O3` auto-vectorised build is reported separately | Otherwise gcc already vectorises part of the "scalar" code and the NEON gain is meaningless |
| NEON code | Intrinsics (`arm_neon.h`), generated assembly checked with `objdump` | Hand-written assembly is a last resort |
| Language and build | C11, CMake, ctest | C++ or Rust add nothing here and sit further from the registers |
| Threads | Persistent pthread pool, split over output channels | Spawning threads per inference costs about as much as the inference |
| Memory | One arena allocated once, buffer plan computed at load time | Per-layer `malloc` gives unstable latency and a harder-to-explain RSS |

## Measurement protocol (Pi 5)

- CPU governor `performance`, active cooler.
- Batch 1, real test tiles.
- 20 untimed warm-up inferences, then 1,000 timed ones with `clock_gettime(CLOCK_MONOTONIC)`.
- 3 independent processes per configuration; I report the median of the p50 and p95 values and their spread.
- 1 thread and 4 threads.
- CPU temperature and clock logged; a run is rejected above 80 °C or if throttling is reported.
- Peak RSS from `getrusage`.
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
- The Pi runs Kali Linux without SSH; results come back by USB stick or `git push` from the Pi.
