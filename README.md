# int8-neon-inference-pi5

[![tests](https://github.com/amine-belkacem/int8-neon-inference-pi5/actions/workflows/tests.yml/badge.svg)](https://github.com/amine-belkacem/int8-neon-inference-pi5/actions/workflows/tests.yml)

Most people deploy a quantized network through a black box: export to ONNX or TFLite, call `run()`, read a latency. I wanted to know what actually happens inside. So I am writing my own int8 inference engine in C for a small EuroSAT land-use CNN, then rewriting its hot loop with ARM NEON (`SDOT`), and measuring it on a Raspberry Pi 5 against PyTorch FP32 and ONNX Runtime FP32/int8.

The rule I set myself: the engine has to give **the same bytes** as an integer reference model, layer by layer, on every test tile. Speed only counts once that holds.

> **Status: milestone 2 done.** The scalar C engine matches the integer reference bit for bit on every layer of every test tile. Nothing has run on the Pi yet, so this README makes no speed claim.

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

- `ctest`: 7 tests (CRC-32, build info, requantization, every kernel on hand-computed cases, the model loader against corrupted files, layer-by-layer vectors, no allocation in inference).
- `pytest`: 50 tests. Each op on hand-sized inputs with the arithmetic in a comment, including the classic bug of padding with 0 instead of the input zero-point (injecting that bug on purpose fails 3 tests, with logits 199 LSB off). The blob is checked for round trip, CRC, alignment and reproducibility. The reference is checked against ORT on 32 real test tiles.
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

The test tiles are decoded once into `data/test_tiles.npz` (SHA-256 `355d91e5...`, recorded in every result) and copied as-is to the Pi later, so both machines see the same input bytes whatever their JPEG decoder.

## Next

Milestone 3: first measurements on the Raspberry Pi 5. PyTorch FP32, ONNX Runtime FP32 and int8, and this scalar engine, under the protocol of the spec. The engine is expected to be far behind ONNX Runtime at this point; the gap is what milestones 4 to 6 work on.

## Model and data

[`models/cnn_scratch_int8.onnx`](models/cnn_scratch_int8.onnx) and its FP32 twin come from my [eurosat-onboard-transfer](https://github.com/amine-belkacem/eurosat-onboard-transfer) project: a 1.2 M-parameter VGG-style CNN trained from scratch on EuroSAT RGB, quantized there with ONNX Runtime static QDQ. SHA-256 and origin commit are in [`models/manifest.json`](models/manifest.json), and a test checks the files against it.

Dataset: [EuroSAT](https://github.com/phelber/EuroSAT) (Helber et al., 2019), MIT license. The test split in [`splits/test.csv`](splits/test.csv) is the one frozen in eurosat-onboard-transfer, and 32 of its tiles are committed in `tests/data/` for CI.

## License

MIT, see [`LICENSE`](LICENSE).
