# Orin edge

Work on a Jetson Orin Nano: what the board is, whether the software can see the GPU, how long inference takes, and what a model costs before it runs. Later pieces will compress and deploy models, then run vision, audio, and a local language model on the device.

A missing read comes back as an explicit unknown, with the path and the reason. Numbers keep the command or file they came from.

## What it measures

**Board.** Module name, visible RAM, root disk, whether an NVMe drive is fitted, PCIe capability versus the link that trained, thermal zones, and power mode.

**Software.** PyTorch version and CUDA visibility, the CUDA toolkit manifest, OpenCV, TensorRT, and the L4T release. A stock PyPI torch wheel and a virtual environment that cannot see the system TensorRT package are reported as findings.

**Timing.** Each iteration waits for the GPU to finish before the clock stops. The leading samples that are still far above the settled tail are warm-up. The rest of the run is summarized with mean, standard deviation, and interpolated percentiles, then checked for a split population and for drift from the first third to the last third. Power mode and sysfs telemetry are recorded with the timings.

**Model cost.** From a layer graph, not from a loaded weight file: learnable parameters, stored bytes including batch-norm buffers, peak activation memory from a liveness pass, and a MAC count converted to FLOPs under a named convention.

## Layout

| File | Role |
| --- | --- |
| `board.py` | Hardware identity |
| `env.py`, `software.py` | Interpreter and installed stack |
| `bench.py`, `timing.py` | Synchronized inference timing |
| `graph.py`, `complexity.py`, `analyze.py` | Static model cost |

## Run

On the Jetson:

```bash
sudo python3 board.py
python3 software.py
python3 timing.py
python3 analyze.py
```

`board.py` needs root for PCIe link status. `timing.py` needs a CUDA build of PyTorch and torchvision. `analyze.py` writes `complexity_results.json` for a small residual network used as a fixture. Generated JSON is local output, not source.
