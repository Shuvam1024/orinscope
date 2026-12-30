# orinscope

Measurement-first edge AI on the NVIDIA Jetson Orin Nano.

orinscope covers the whole path a model takes to run on a small board. It
checks what the board is, whether the software can actually see the GPU, how
long inference really takes, and what a model costs before it runs. It then
makes the model smaller, checks that the optimized version still gives the
same answers, and puts it to work on camera frames and microphone audio.

Every number keeps track of where it came from. A probe that can't read
something returns an explicit unknown with the path and the reason, so nothing
gets a silent default, and every report is plain JSON.

<p align="center">
  <img src="docs/figures/av_sync.png" width="820" alt="Audio-to-camera skew for 20 paired knocks recorded on the Jetson, and matching-window coverage">
</p>

## What it does

| Stage | Module | What it answers |
| --- | --- | --- |
| Board | `orinscope.device.board` | Module, RAM, root disk, NVMe, PCIe link trained vs. capable, thermal zones, power mode |
| Software | `orinscope.device.software` | PyTorch build and CUDA visibility, CUDA toolkit, OpenCV build, TensorRT bindings, L4T release, checked against a version lock |
| Telemetry | `orinscope.device.telemetry` | CPU clock pinning, GPU load, INA3221 power rails, temperatures |
| Timing | `orinscope.bench` | Synchronized per-iteration timing, warm-up detection, steady-state percentiles, split populations, drift |
| Model cost | `orinscope.cost` | Parameters, stored bytes, peak activation memory (liveness), MACs/FLOPs, arithmetic intensity per layer |
| Pruning | `orinscope.compress.prune` | Magnitude masks vs. L2 channel removal (propagated into the next layer), with dense / masked / sparse storage accounting |
| Quantization | `orinscope.compress.quantize` | FP16 and INT8 (per-tensor/channel, sym/asym, min-max/percentile/MSE clip), calibration policies, a Pareto front |
| Distillation | `orinscope.compress.distill` | Temperature tables, T² scaling, real loss shares under `alpha`, step-cost ledger vs. stopwatch, whether a gain survives INT8 |
| Deployment | `orinscope.deploy.agreement` | Latency/jitter, speedup in ratio and milliseconds, output drift, top-1 parity, a margin certificate that no prediction can flip |
| Frames | `orinscope.vision.frames` | Bytes per frame across seven formats, pre-processing traffic, frame health (black / flat / dark / scene), CSI capture |
| Faces | `orinscope.vision.faces` | RFB-320 face detection on ONNX Runtime with vectorized NMS |
| Edges | `orinscope.vision.edges` | Canny in NumPy/SciPy, fully vectorized (connected-component hysteresis) |
| Threshold | `orinscope.vision.threshold` | Otsu thresholding and morphological cleanup |
| Audio capture | `orinscope.audio.wav` | RIFF geometry, truncation, levels in dBFS, crest factor, clipping, bits in use, capture-record audit |
| Spoken events | `orinscope.audio.events` | Streaming-plan checks, honest rates, precision at a real base rate, hysteresis, k-of-n vote, refractory muting, collar matching |
| A/V sync | `orinscope.audio.sync` | Grid quantization floor, stamp splits, sample-clock drift, skew from paired events, matching-window coverage |

## Requirements

**On the board:** Jetson Orin Nano (developed on the 8 GB developer kit) with
JetPack 6 (L4T 36.x, CUDA 12.6), Python 3.10. For timing real models, use
NVIDIA's Jetson PyTorch wheel, not the PyPI one; `orinscope software` flags a
CPU-only wheel. Create virtual environments with `--system-site-packages` so
the JetPack TensorRT and OpenCV (GStreamer) bindings stay visible. A CSI camera
and a USB microphone are needed for the capture commands.

**Anywhere else:** everything except live capture and GPU timing runs on a
normal x86 or Apple Silicon machine with Python 3.10+, including the full test
suite.

## Quickstart

```bash
git clone https://github.com/Shuvam1024/orinscope.git
cd orinscope
python3 -m venv --system-site-packages .venv && . .venv/bin/activate
pip install -e ".[vision]"        # add ,dev for tests and lint

orinscope --help
```

On the Jetson:

```bash
sudo -E orinscope board                      # root for the PCIe link status
orinscope software                           # checked against configs/stack_lock.json
orinscope telemetry
orinscope bench --model resnet18 --iterations 200 --out runs/resnet18.json
orinscope bench --model resnet18 --fp16 --out runs/resnet18_fp16.json
orinscope frame --out runs/frame.json        # captures from the CSI camera
arecord -D plughw:2,0 -f S16_LE -r 16000 -c 1 -d 10 clip.wav   # card,device from arecord -l
orinscope wav clip.wav --rate 16000 --channels 1 --bits 16
```

Anywhere:

```bash
orinscope cost                               # configs/graphs/resnet_tiny.json
orinscope prune                              # configs/models/tinyconv.json, or any .npz of weights
orinscope quantize
orinscope distill configs/examples/distill.json
orinscope agree configs/examples/agreement.json
orinscope faces photo.jpg --draw faces.png
orinscope edges photo.jpg --save edges.png
orinscope otsu scan.png --min-area 50 --save mask.png
orinscope events --plan configs/events_plan.json
orinscope sync --session data/measurements/av_sync_session.json
```

Every command prints JSON, and `--out path.json` also saves it. `orinscope prune`
and `quantize` accept an `.npz` exported from a PyTorch `state_dict`
(`np.savez("w.npz", **{k: v.numpy() for k, v in sd.items()})`).

## Results

### Measured on the Jetson

These come from runs recorded on the board, kept in
[`data/measurements/`](data/measurements).

- **Camera frame.** One 1920×1080 CSI frame classified as a usable scene
  (mean luma 0.31). Streaming it at 30 fps costs 93.3 MB/s as NV12 and twice
  that, 186.6 MB/s, once converted to BGR, before any resize or cast.
- **Microphone capture.** A 10 s voice clip at 44.1 kHz, 16-bit mono had a
  consistent header and whole frames. It peaked at −25.3 dBFS with RMS −51.0 dBFS
  (25.7 dB crest factor) and no clipping, so it used only about 11.8 of its
  16 bits. Of the 13 capture choices, only the 3 stored in the WAV header could
  be recovered.
- **Audio/video sync.** 20 knocks were seen by both the microphone (100 ms hop)
  and the camera (33.3 ms frames). Audio decisions lag camera decisions by a
  median of **681 ms**. The grid quantization alone would be covered 95% of the
  time by a ±54 ms window, but the measured residuals need ±151 ms. Most of the
  disagreement is timing jitter in the pipeline, not grid rounding, so the
  matching window has to be sized from measurements. Camera-side processing
  took 3.3 ms median (4.1 ms max) from frame available to decision.
- **Faces and edges.** An earlier, loop-based version ran face detection on a
  1920×1440 photo in under a second on the Jetson CPU, while its Canny took
  about 32 s, nearly all of it in per-pixel Python loops. That is why the
  current Canny is fully vectorized.

### Computed from the fixtures (reproducible anywhere)

These are exact outputs of the commands above on the checked-in fixtures, not
device measurements.

**Model cost** (`orinscope cost`, a small residual network at 32×32, FP32):
78,042 parameters, 315 KB stored, 197 KB peak activation memory, 12.5 M MACs.
The 3×3 convolutions reach 11–46 FLOPs per byte moved, while batch norm, ReLU,
the residual adds, and pooling sit at zero. Counted by layer, most of the
network is bound by memory bandwidth, not arithmetic.

**Pruning** (`orinscope prune`, 24,112 fixture weights):

<p align="center"><img src="docs/figures/pruning_storage.png" width="560" alt="Stored size versus pruning ratio for masks and channel removal"></p>

| Ratio | Magnitude mask: params | Dense + bitmap | Channel removal: params | Dense file |
| --- | --- | --- | --- | --- |
| 0.25 | 24,112 (25% zero) | 99.5 KB | 13,764 | 55.1 KB |
| 0.50 | 24,112 (50% zero) | 99.5 KB | 6,296 | 25.2 KB |
| 0.75 | 24,112 (75% zero) | 99.5 KB | 1,708 | 6.8 KB |

A 75% mask zeroes three quarters of the weights and shrinks nothing, and
storing the mask makes the file bigger than the 96.4 KB original. Removing
channels shrinks each layer and the input axis of the next, so the savings
compound.

**Quantization** (`orinscope quantize`): per-channel INT8 roughly halves the
weight error of per-tensor INT8 (0.61% vs. 1.05% relative) for 2% more bytes
spent on scales. Two INT8 files can be the same 24,600 bytes and differ only in
calibration. Calibrating on the narrowest class clips 31% of activations and
raises activation error from 1.6% to 79%, and only the calibration record shows it.

### To measure on the device

Fill these in from `runs/` after running the commands on the board:

| Measurement | Command | Result |
| --- | --- | --- |
| ResNet-18 FP32, batch 1, p50 / p95 latency | `orinscope bench` | _to be measured_ |
| ResNet-18 FP16, batch 1, p50 / p95 latency | `orinscope bench --fp16` | _to be measured_ |
| TensorRT engine vs. PyTorch: speedup and top-1 parity | `orinscope agree` | _to be measured_ |
| Vectorized Canny on a 1920×1440 photo, CPU | `orinscope edges` | _to be measured_ |
| Board power during inference (25 W mode) | `orinscope telemetry` | _to be measured_ |

## Repository layout

| Path | Contents |
| --- | --- |
| `orinscope/core/` | Provenance-tagged readings, statistics, JSON output |
| `orinscope/device/` | Board identity, software stack, live telemetry (behind a swappable filesystem/command view) |
| `orinscope/bench/` | Synchronized timer, torchvision workload, run analysis |
| `orinscope/cost/` | Layer graph with shape inference, static cost analysis |
| `orinscope/compress/` | Weight sets, pruning, quantization, distillation |
| `orinscope/deploy/` | Backend agreement checks |
| `orinscope/vision/` | Frames, faces, edges, thresholding, image I/O |
| `orinscope/audio/` | WAV checks, spoken events, A/V sync |
| `orinscope/cli.py` | The `orinscope` command |
| `configs/` | Fixture model and graph, stack lock, event plan, example inputs |
| `data/measurements/` | Outputs recorded on the Jetson |
| `models/` | The 1.2 MB RFB-320 face detector (MIT) and its checksum |
| `scripts/` | `fetch_models.sh`, `make_figures.py` |
| `docs/figures/` | README figures, regenerated from repository data |
| `tests/` | pytest suite; hardware is faked with a temporary filesystem root, so it runs without a Jetson |

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check . && ruff format --check .
python scripts/make_figures.py      # needs matplotlib
```

CI runs lint and the test suite on Python 3.10 and 3.12 for every push.

## Roadmap

- **TensorRT engines:** build FP16 and INT8 engines with `trtexec` and feed
  their timings and outputs straight into `orinscope agree`.
- **Local language model:** run a small quantized LLM with llama.cpp on the
  GPU and measure tokens per second, time to first token, memory, and power
  across quantization levels.
- **Live A/V pipeline:** a streaming loop that uses `events` and `sync` on live
  camera and microphone input instead of recorded sessions.
- **Power and energy per inference:** sample INA3221 rails during `bench`
  and report millijoules per frame for each power mode.
- **Real weights end to end:** prune and quantize a trained classifier
  exported to `.npz`, then check accuracy after deployment.
- **More boards:** keep the device layer generic enough for other Jetson
  modules and a Raspberry Pi baseline.

## Background

orinscope grew out of the labs in an edge AI course at the University of
Maryland (ENEE459L), built around the same Orin Nano. It has since been
rewritten from scratch as a standalone toolkit, and it keeps growing past the
course.

## License

MIT. See [LICENSE](LICENSE). The bundled face detector is from
[Ultra-Light-Fast-Generic-Face-Detector-1MB](https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB) (MIT).
