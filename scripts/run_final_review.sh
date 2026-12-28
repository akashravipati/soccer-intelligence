#!/bin/bash
# Consolidate existing caches into one native-playable review. Run from project root.
set -euo pipefail
output_dir=${1:-outputs/final-review}
python=outputs/pnl-env/bin/python
if [[ ! -d "$output_dir" ]]; then
    "$python" -u scripts/final_review.py --output-dir "$output_dir"
fi
# Convert to a temporary file so an interrupted conversion can be retried safely.
# Keep the intermediate MP4 until the final native video has been verified.
if [[ ! -s "$output_dir/review.m4v" ]]; then
    temp_video="$output_dir/.review-converted.m4v"
    rm -f "$temp_video"
    avconvert --source "$output_dir/review.mp4" --preset PresetHighestQuality --output "$temp_video"
    PYTHONPATH=scripts "$python" - "$temp_video" <<'PY'
import sys
from full_pitch import verify_video
verify_video(sys.argv[1],3538,11.158771210496434)
PY
    mv "$temp_video" "$output_dir/review.m4v"
fi
PYTHONPATH=scripts "$python" - "$output_dir" <<'PY'
import sys
from pathlib import Path
from full_pitch import verify_video
from participant_filter import read, require
folder=Path(sys.argv[1])
require(folder.resolve().is_relative_to(Path('outputs').resolve()),'Choose an ignored output directory')
summary=read(folder/'summary.json')
require(summary['scope']=='full recording' and summary['video_frames_verified']==3538,'Unexpected final review')
verify_video(folder/'review.m4v',3538,11.158771210496434)
(folder/'review.mp4').unlink(missing_ok=True)
print(folder/'review.m4v')
PY
