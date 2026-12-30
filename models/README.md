# Models

| File | Size | Used by | Source | License |
| --- | --- | --- | --- | --- |
| `version-RFB-320.onnx` | 1.2 MB | `orinscope faces` | [Ultra-Light-Fast-Generic-Face-Detector-1MB](https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB) | MIT |

The face detector is small enough to keep in the repository so the vision tests
run anywhere. `scripts/fetch_models.sh` re-downloads it and checks it against
`SHA256SUMS`.

Larger models (torchvision classifiers for `orinscope bench`, TensorRT engines)
are not stored here: torchvision builds them on first use, and TensorRT engines
are specific to one GPU, JetPack, and TensorRT version, so they are always built
on the board.
