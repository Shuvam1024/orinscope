#!/usr/bin/env bash
# Download the models orinscope uses into models/.
set -euo pipefail
cd "$(dirname "$0")/../models"

# RFB-320 face detector (MIT), from Ultra-Light-Fast-Generic-Face-Detector-1MB.
url="https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/raw/master/models/onnx/version-RFB-320.onnx"
if [ ! -f version-RFB-320.onnx ]; then
  curl -fL --retry 3 -o version-RFB-320.onnx "$url"
fi
sha256sum -c SHA256SUMS
