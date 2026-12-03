# Orin edge

Work on a Jetson Orin Nano: what the board is, whether the software can see the GPU, how long inference takes, and what a model costs before it runs. Later pieces compress and deploy models, then run vision, audio capture checks, and spoken-event detection on device.

A missing read comes back as an explicit unknown, with the path and the reason. Numbers keep the command or file they came from.

## What it measures

**Board.** Module name, visible RAM, root disk, whether an NVMe drive is fitted, PCIe capability versus the link that trained, thermal zones, and power mode.

**Software.** PyTorch version and CUDA visibility, the CUDA toolkit manifest, OpenCV, TensorRT, and the L4T release. A stock PyPI torch wheel and a virtual environment that cannot see the system TensorRT package are reported as findings.

**Timing.** Each iteration waits for the GPU to finish before the clock stops. The leading samples that are still far above the settled tail are warm-up. The rest of the run is summarized with mean, standard deviation, and interpolated percentiles, then checked for a split population and for drift from the first third to the last third. Power mode and sysfs telemetry are recorded with the timings.

**Model cost.** From a layer graph, not from a loaded weight file: learnable parameters, stored bytes including batch-norm buffers, peak activation memory from a liveness pass, a MAC count converted to FLOPs under a named convention, and arithmetic intensity: FLOPs per byte moved for each layer and the whole model, with every input, weight, buffer, and output read from or written to DRAM once. On the fixture network the 3×3 convolutions reach 11 to 34 FLOPs per byte while batch norm, ReLU, add, and pooling sit at zero, so most of the layers are bound by memory, not arithmetic.

**Pruning.** Magnitude masking and L2 channel removal, swept across ratios on a small generated convolutional model. Each row keeps the requested ratio next to the reduction actually achieved, the bytes under dense, masked, or sparse storage, and which kind of removal it was. A 75% mask zeroes three quarters of the weights and shrinks nothing: the parameter count is unchanged and a framework-style mask doubles the file. Removing 75% of the channels cuts the parameters and the dense file by about three quarters.

**Quantization.** FP32, FP16, and INT8 with per-tensor or per-channel scales, symmetric or asymmetric, and a min-max, percentile, or MSE clip. Each configuration reports weight and activation error, the fraction of activations clipped, stored bytes including scales and zero points, and effective bits per weight, and a Pareto front over bits and weight error picks the ones nothing else beats. Two INT8 per-channel files can be the same 12,460 bytes and differ only in calibration: calibrating on the narrowest of four activation classes clips about half the activations and raises activation error from 0.003 to 0.65. The file does not show that; only the calibration record does.

**Frames.** What a camera frame costs on the memory bus before inference: bytes per frame in seven formats from the CSI wire to padded BGRx, stream bandwidth, and the read-plus-write cost of an NV12-to-BGR conversion, a resize to the 224×224 model input, and a uint8-to-fp32 cast. At 1920×1080 the fp32 cast alone moves 31 MB, five times the BGR frame. The frame's luma statistics classify it as black, flat, dark, or a usable scene, so a covered lens or a dead sensor is caught before its numbers are trusted. It prices an image file, or captures one frame from the CSI camera through GStreamer.

**Faces and edges.** Face detection with RFB-320, a 1.2 MB ONNX model that scores 4,420 candidate boxes on a 320×240 input; a hand-written non-maximum suppression collapses the overlapping boxes to one per face. Next to it, a Canny edge detector written in NumPy and SciPy without OpenCV: Gaussian smoothing, Sobel gradients, thinning each edge to one pixel along its gradient, and hysteresis that keeps weak edges only when they touch strong ones. On a 1920×1440 photo on the Jetson's CPU, detection takes under a second; the edge detector takes about 32 seconds, almost all of it in the per-pixel Python loops.

**Backend agreement.** Before swapping a framework model for an optimized engine, check that it is faster and that it still gives the same answers. Latency comes out as p50, p95, p99, the worst sample, and jitter; speedup as both a ratio and milliseconds saved, since a 4× win on a 0.02 ms kernel saves nothing. Output drift is the largest absolute and relative deviation with the index where it happens, relative error dividing by a floor so near-zero logits don't blow it up. Top-1 agreement compares predicted classes row by row, and the decision margin certifies that no prediction can flip when every top-two gap is wider than the measured deviation. NaN, infinity, booleans, and negative durations raise rather than average in.

**Audio capture.** Checks a WAV recording before anything listens to it. The header's sample rate, channels, and bit depth are compared with what the session said, and the data size has to divide into whole frames or the capture was cut off mid-write. Levels come out in dBFS with the crest factor and the count of samples at the rail, and a peak converts to the number of quantizer bits the signal actually reaches: a 16-bit clip peaking at −25 dBFS uses under 12 of them. The thirteen capture choices, from microphone distance to high-pass filter, are audited too; only three live in the WAV header, and the other ten exist only if someone wrote them down.

**Shared clocks.** Audio hops and camera frames disagree before anything goes wrong. The quantisation floor is the worst-case and RMS disagreement forced by the two grids, a stamp triple splits driver delay from code delay, and clock agreement checks that two processes read the same monotonic clock. A matching window is then sized against trapezoidal coverage of residual skew.

**Spoken events.** A window score is not an event. The streaming plan is checked first (`k ≤ n`, leave below enter, hop no longer than the window). Window decisions become a confusion matrix and rates that return `None` when a denominator is zero, then an hour-scale precision under a rare base rate. Temporal smoothing applies hysteresis, a causal k-of-n vote, and refractory muting, and predicted onsets are matched to truth inside a collar.

## Layout

| File | Role |
| --- | --- |
| `board.py` | Hardware identity |
| `env.py`, `software.py` | Interpreter and installed stack |
| `bench.py`, `timing.py` | Synchronized inference timing |
| `graph.py`, `complexity.py`, `analyze.py` | Static model cost |
| `tensors.py`, `tinyconv.json` | Generated weights and activation samples |
| `prune.py`, `prune_report.py` | Pruning sweep and storage accounting |
| `quantize.py`, `quantize_report.py` | Precision policies, calibration, and the Pareto front |
| `frames.py` | Camera frame bus cost and frame health |
| `faces.py`, `version-RFB-320.onnx` | Face detection and Canny edges |
| `agreement.py`, `agreement_example.json` | Latency, speedup, and output agreement between two backends |
| `audio.py` | WAV geometry, level, bit use, and capture record checks |
| `events.py` | Streaming plan checks, window decisions, and onset matching |
| `clocks.py` | Grid floors, stamp triples, and matching-window coverage |

## Run

On the Jetson:

```bash
sudo python3 board.py
python3 software.py
python3 timing.py
python3 analyze.py
python3 prune_report.py
python3 quantize_report.py
python3 frames.py photo.png      # or no argument to capture from the camera
python3 faces.py photo.jpg
python3 agreement.py agreement_example.json
arecord -D plughw:2,0 -f S16_LE -r 44100 -c 1 -d 10 clip.wav   # card,device from arecord -l
python3 audio.py clip.wav
python3 events.py
python3 clocks.py
```

`board.py` needs root for PCIe link status. `timing.py` needs a CUDA build of PyTorch and torchvision. `analyze.py` writes `complexity_results.json` for a small residual network used as a fixture. `prune_report.py` prints the sweep and writes `prune_sweep.json`; `--storage sparse` and `--mask-encoding bitmap` change how the bytes are counted. `quantize_report.py` prints the precision table and writes `quantization_results.json`. `frames.py` needs OpenCV and, to capture, a camera overlay enabled with `jetson-io`; it writes `frame_report.json`. `faces.py` needs ONNX Runtime and SciPy, and writes `faces_detected.png` and `edges.png`. `agreement.py` reads timings and outputs for two backends from JSON and writes `agreement_results.json`. `audio.py` writes `<clip>_report.json` next to the WAV. `events.py` runs a short plan/decision/onset demo and writes `events_demo.json`. `clocks.py` runs a clock-floor and window-coverage demo and writes `clocks_demo.json`. Generated JSON is local output, not source.
