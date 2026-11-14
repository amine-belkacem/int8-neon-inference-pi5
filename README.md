# int8-neon-inference-pi5

[![tests](https://github.com/amine-belkacem/int8-neon-inference-pi5/actions/workflows/tests.yml/badge.svg)](https://github.com/amine-belkacem/int8-neon-inference-pi5/actions/workflows/tests.yml)

Most people deploy a quantized network through a black box: export to ONNX or TFLite, call `run()`, read a latency. I wanted to know what actually happens inside. So I am writing my own int8 inference engine in C for a small EuroSAT land-use CNN, then rewriting its hot loop with ARM NEON (`SDOT`), and measuring it on a Raspberry Pi 5 against PyTorch FP32 and ONNX Runtime FP32/int8.

The rule I set myself: the engine has to give **the same bytes** as an integer reference model, layer by layer, on every test tile. Speed only counts once that holds.

> **Status: milestone 0.** Repository skeleton, specification and CI. There is no engine code and no measurement yet, so this README makes no performance claim.

## What is planned

- [`docs/SPEC.md`](docs/SPEC.md): requirements with numeric pass criteria, architecture, design choices and the alternatives I rejected, measurement protocol, test plan. Frozen before writing any engine code.
- Milestones: integer reference in Python (M1), bit-exact scalar C engine (M2), first Pi 5 measurements (M3), NEON `SDOT` kernel (M4), cache and memory work (M5), multithreading (M6), final campaign and Pareto front (M7).

## Model

[`models/cnn_scratch_int8.onnx`](models/cnn_scratch_int8.onnx) comes from my [eurosat-onboard-transfer](https://github.com/amine-belkacem/eurosat-onboard-transfer) project: a 1.2 M-parameter VGG-style CNN trained from scratch on EuroSAT RGB (98.69 % FP32 test accuracy), quantized there with ONNX Runtime static QDQ. Its SHA-256 and origin commit are in [`models/manifest.json`](models/manifest.json), and a test checks the file against it.

Dataset: [EuroSAT](https://github.com/phelber/EuroSAT) (Helber et al., 2019), MIT license.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
python -m pytest
```

Every test compares a result with a value I worked out by hand (the derivation is in a comment next to it) and fails with `ECHEC <name>: obtenu=<value> attendu=<value>`.

## License

MIT, see [`LICENSE`](LICENSE).
