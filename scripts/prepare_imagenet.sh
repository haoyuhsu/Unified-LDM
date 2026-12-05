#!/usr/bin/env bash
# Prepare the ImageNet-1K (ILSVRC2012) training set in the ImageFolder layout read by train_imagenet.py:
#
#   <root>/train/n01440764/n01440764_10026.JPEG
#   <root>/train/n01443537/...
#
#   bash scripts/prepare_imagenet.sh /path/to/imagenet
#
# ILSVRC2012_img_train.tar (138 GB) is downloaded into <root> unless it is already there. Access to
# ImageNet requires accepting its terms at https://image-net.org; if the download is refused, fetch
# the archive with your account and place it in <root> before running this script.
# Evaluation needs no ImageNet images: gFID uses the reference statistics from scripts/download_fid_stats.sh.
set -euo pipefail

ROOT="${1:?usage: bash scripts/prepare_imagenet.sh /path/to/imagenet}"
ARCHIVE="ILSVRC2012_img_train.tar"
mkdir -p "$ROOT/train"
cd "$ROOT"

if [[ ! -f "$ARCHIVE" ]]; then
    wget -c "https://image-net.org/data/ILSVRC/2012/$ARCHIVE"
fi

# The archive holds one tar per class; unpack each into its own directory.
tar -xf "$ARCHIVE" -C train
for class_tar in train/*.tar; do
    class_dir="${class_tar%.tar}"
    mkdir -p "$class_dir"
    tar -xf "$class_tar" -C "$class_dir"
    rm -f "$class_tar"
done

echo "classes: $(find train -mindepth 1 -maxdepth 1 -type d | wc -l) (expected 1000)"
echo "images:  $(find train -name '*.JPEG' | wc -l) (expected 1281167)"
echo "Training set is ready at $ROOT/train; $ROOT/$ARCHIVE can now be deleted."
