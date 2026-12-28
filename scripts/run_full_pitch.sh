#!/bin/bash
# Native Terminal entry point. Reuse completed calibration and video stages.
set -euo pipefail
cd "$(dirname "$0")/.."
manual=${1:-}
destination=${2:-outputs/full-pitch}
args=(--discover-pnl --output-dir "$destination")
if [[ -n "$manual" ]]; then
  args+=(--manual "$manual")
fi
PYTORCH_ENABLE_MPS_FALLBACK=0 outputs/pnl-env/bin/python -u scripts/full_pitch.py "${args[@]}"
if [[ ! -f "$destination/playback.m4v" ]]; then
  tmp="$destination/playback.partial.m4v"
  avconvert --source "$destination/review.mp4" --preset PresetHighestQuality --output "$tmp" --replace
  outputs/pnl-env/bin/python - "$tmp" <<'PY'
import sys,cv2
cap=cv2.VideoCapture(sys.argv[1])
assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-11.158771210496434)<.001
for _ in range(3538):
    ok,image=cap.read()
    assert ok and image.shape[:2]==(600,1920)
assert not cap.grab()
cap.release()
PY
  mv "$tmp" "$destination/playback.m4v"
fi
printf 'Playback: %s/playback.m4v\nSummary: %s/summary.json\n' "$destination" "$destination"
if [[ -f "$destination/manual-editor.html" ]]; then
  printf 'Landmark editor: %s/manual-editor.html\n' "$destination"
fi
