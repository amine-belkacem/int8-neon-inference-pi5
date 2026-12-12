# int8-neon-inference-pi5

[![tests](https://github.com/amine-belkacem/int8-neon-inference-pi5/actions/workflows/tests.yml/badge.svg)](https://github.com/amine-belkacem/int8-neon-inference-pi5/actions/workflows/tests.yml)

Most people deploy a quantized network through a black box: export to ONNX or TFLite, call `run()`, read a latency. I wanted to know what actually happens inside. So I am writing my own int8 inference engine in C for a small EuroSAT land-use CNN, then rewriting its hot loop with ARM NEON (`SDOT`), and measuring it on a Raspberry Pi 5 against PyTorch FP32 and ONNX Runtime FP32/int8.

The rule I set myself: the engine has to give **the same bytes** as an integer reference model, layer by layer, on every test tile. Speed only counts once that holds.

> **Status: milestone 3 done.** The scalar C engine is bit-exact on the Raspberry Pi 5 too, and agrees with ONNX Runtime int8 there on every tile. It is also, as expected at this stage, 29 times slower than ONNX Runtime on one core. The NEON work starts now.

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

- `ctest`: 8 tests (CRC-32, build info, requantization, every kernel on hand-computed cases, the model loader against corrupted files, layer-by-layer vectors, a smoke run of the benchmark binary, no allocation in inference).
- `pytest`: 59 tests. Each op on hand-sized inputs with the arithmetic in a comment, including the classic bug of padding with 0 instead of the input zero-point (injecting that bug on purpose fails 3 tests, with logits 199 LSB off). The blob is checked for round trip, CRC, alignment and reproducibility. The reference is checked against ORT on 32 real test tiles.
- CI on every push: Python tests, x86 C build plus ASan/UBSan, and an aarch64 Cortex-A76 cross-build run under QEMU.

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

On the Pi, with the repository and `data/test_tiles.npz` copied over, `bash scripts/run_on_pi.sh` builds, tests, checks bit-exactness, measures accuracy and runs the benchmark (about 40 minutes once the Python packages are installed). Details in [`docs/RASPBERRY_PI.md`](docs/RASPBERRY_PI.md). Back on the PC, `python scripts/plot_m3.py` draws the figure from the results.

## Next

Milestone 4: NEON. First a micro-benchmark that measures the real `SDOT` peak of one Cortex-A76 core, then convolution kernels built on it, bit-exact like everything else, and measured against both the scalar and the -O3 builds.

## Model and data

[`models/cnn_scratch_int8.onnx`](models/cnn_scratch_int8.onnx) and its FP32 twin come from my [eurosat-onboard-transfer](https://github.com/amine-belkacem/eurosat-onboard-transfer) project: a 1.2 M-parameter VGG-style CNN trained from scratch on EuroSAT RGB, quantized there with ONNX Runtime static QDQ. SHA-256 and origin commit are in [`models/manifest.json`](models/manifest.json), and a test checks the files against it.

Dataset: [EuroSAT](https://github.com/phelber/EuroSAT) (Helber et al., 2019), MIT license. The test split in [`splits/test.csv`](splits/test.csv) is the one frozen in eurosat-onboard-transfer, and 32 of its tiles are committed in `tests/data/` for CI.

## License

MIT, see [`LICENSE`](LICENSE).
