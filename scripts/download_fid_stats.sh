#!/usr/bin/env bash
# Download the files needed for gFID / IS evaluation on ImageNet 256x256 into weights/fid/:
#   - InceptionV3 weights (torch-fidelity)
#   - ImageNet 256x256 reference statistics (from JiT, https://github.com/LTH14/JiT)
set -euo pipefail

OUT_DIR="${1:-weights/fid}"
mkdir -p "$OUT_DIR"
wget -nc -P "$OUT_DIR" \
    https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth \
    https://raw.githubusercontent.com/LTH14/JiT/main/fid_stats/jit_in256_stats.npz
echo "FID files are in $OUT_DIR"
