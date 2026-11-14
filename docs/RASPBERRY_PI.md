# Running the measurements on the Raspberry Pi 5

My setup: Raspberry Pi 5 (16 GB), active cooler, Kali Linux 64-bit, keyboard and screen, no SSH. The repository is private for now, so the code goes over on a USB stick rather than through `git clone`.

## On the PC

```bash
git archive --format=tar.gz --prefix=int8-neon-inference-pi5/ -o int8-neon-inference-pi5.tar.gz HEAD
```

Copy `int8-neon-inference-pi5.tar.gz` and `data/test_tiles.npz` (50 MB, decoded once on the PC so both machines see the same bytes) to the stick.

## On the Pi

```bash
sudo apt update && sudo apt install -y build-essential cmake python3-venv python3-dev
cd ~ && tar xzf /media/$USER/<stick>/int8-neon-inference-pi5.tar.gz
cd int8-neon-inference-pi5 && mkdir -p data && cp /media/$USER/<stick>/test_tiles.npz data/
bash scripts/run_on_pi.sh --quick     # ~10 min: checks the setup, numbers not kept
bash scripts/run_on_pi.sh             # the real run, 1.5 to 2 hours
```

Close the browser and anything else that uses the CPU before the real run, and leave the Pi alone while it runs. The script:

1. checks it is on aarch64 and that the test tiles are there;
2. creates `.venv-pi` with the pinned versions of `requirements-pi.txt` (PyTorch is a ~460 MB download);
3. switches the CPU governor to `performance` until the next reboot (asks for the sudo password);
4. builds the engine twice, `-O2 -fno-tree-vectorize` (the truly scalar baseline) and `-O3`, both with `-mcpu=cortex-a76`, and runs every C and Python test;
5. checks that both builds give exactly the reference bytes on the 4,050 tiles (`results/pc/golden_reference.npz`, computed on the PC; the reference is integer-only, so it is the same on any machine);
6. measures the accuracy of every runtime and requirement E4 (ONNX Runtime int8 on ARM against my reference);
7. runs the latency benchmark: 9 configurations x 3 repetitions x 1,000 timed runs, plus the Python call-overhead measurements.

It ends by writing `results_pi_<date>.tar.gz`. That archive comes back to the PC on the stick, gets unpacked at the repository root, and the figures are drawn there.

A run is flagged invalid, kept, and left out of the statistics if the CPU clock moved, the CPU went above 80 °C, or the firmware reported throttling during the run.
