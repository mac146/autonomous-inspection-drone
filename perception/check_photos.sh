#!/usr/bin/env bash
# Used by check_photos.bat: check a Windows or Linux folder of photos, then open the report.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -n "${1:-}" ] || { echo "Drag a folder of photos onto check_photos.bat."; exit 1; }
PHOTOS="${1//\"/}"               # Windows can pass the quotes along
case "$PHOTOS" in [A-Za-z]:*) PHOTOS="$(wslpath -a "$PHOTOS")";; esac
PHOTOS="${PHOTOS%/}"
OUT="${PHOTOS}_report"            # next to the photos; the photos are not changed
bash "$HERE/simulation/setup/04_blade_detector_data.sh" --careful
echo "Checking photos. A large one takes up to a minute..."
PY=python3; [ -x "$HOME/venv-drone/bin/python" ] && PY="$HOME/venv-drone/bin/python"
"$PY" "$HERE/perception/inspect_photos.py" "$PHOTOS" --out "$OUT"
[ "${2:-}" = "--no-open" ] || /mnt/c/Windows/explorer.exe "$(wslpath -w "$OUT/index.html")" || true
