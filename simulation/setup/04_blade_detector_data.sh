#!/usr/bin/env bash
# Download what the real-photo blade detector needs into ~/data (about 95 MB).
#   to use the detector:  the pretrained network (14 MB)
#   to retrain it:        also the photos (79 MB, CC BY 4.0, doi 10.6084/m9.figshare.30210175)
# Then: python3 perception/train_blade_detector.py --save
set -euo pipefail
mkdir -p "$HOME/data/wtbd"; cd "$HOME/data"
get() {   # resumes, because the photo site can be slow
  for _ in $(seq 1 30); do
    curl -fL -C - --connect-timeout 20 --speed-limit 500 --speed-time 60 -o "$1.part" "$2" \
      && mv "$1.part" "$1" && return 0
    sleep 4
  done
  echo "Could not download $1" >&2; return 1
}
[ -f mobilenetv2-7.onnx ] || get mobilenetv2-7.onnx \
  https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx
if [ "${1:-}" != "--network-only" ] && [ ! -d "wtbd/WT blade defect dataset" ]; then
  [ -f wtbd.zip ] || get wtbd.zip https://ndownloader.figshare.com/files/61029058
  python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' wtbd.zip wtbd
fi
echo "Ready in $HOME/data"
