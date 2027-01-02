#!/usr/bin/env bash
# Download what the real-photo blade detector needs into ~/data (about 95 MB).
#   to use the detector:  the pretrained network (14 MB)
#   --careful: only the larger one for checking photos after the flight (89 MB)
#   to retrain it:        also the photos (79 MB, CC BY 4.0, doi 10.6084/m9.figshare.30210175)
# Then: python3 perception/train_blade_detector.py --save
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$HOME/data/wtbd"; cd "$HOME/data"
get() {   # resumes, because the photo site can be slow
  for _ in $(seq 1 30); do
    curl -fL -C - --connect-timeout 20 --speed-limit 500 --speed-time 60 -o "$1.part" "$2" \
      && mv "$1.part" "$1" && return 0
    sleep 4
  done
  echo "Could not download $1" >&2; return 1
}
if [ "${1:-}" = "--careful" ]; then
  if [ ! -f dinov2_small.onnx ]; then
    get dinov2_download.onnx https://huggingface.co/onnx-community/dinov2-small/resolve/8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx/model.onnx
    echo "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a  dinov2_download.onnx" | sha256sum -c -
    PY=python3; [ -x "$HOME/venv-drone/bin/python" ] && PY="$HOME/venv-drone/bin/python"
    "$PY" "$HERE/perception/prepare_dinov2.py" dinov2_download.onnx dinov2_small.part
    mv dinov2_small.part dinov2_small.onnx
    rm dinov2_download.onnx
  fi
  exit 0
fi
[ -f mobilenetv2-7.onnx ] || get mobilenetv2-7.onnx \
  https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx
if [ "${1:-}" != "--network-only" ] && [ ! -d "wtbd/WT blade defect dataset" ]; then
  [ -f wtbd.zip ] || get wtbd.zip https://ndownloader.figshare.com/files/61029058
  python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' wtbd.zip wtbd
fi
echo "Ready in $HOME/data"
