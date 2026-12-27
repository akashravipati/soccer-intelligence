#!/bin/bash
# Run from any directory. Completed stages are immutable and checked before use.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -d outputs/extended-osnet ]]; then
  outputs/phase4.5b-encoder-env/bin/python -u scripts/cache_appearance.py \
    --phase1-dir outputs/phase1-extended --checkpoint models/osnet-soccernet.safetensors \
    --expected-sha256 3c6f986ee87b3f496dc423a46a29ab5d5c9cf89863e3abba1200d4fa89af0111 \
    --device mps --reuse-cache outputs/team-pilot-osnet-25s --output-dir outputs/extended-osnet
fi
if [[ ! -d outputs/extended-tracking/D ]]; then
  .venv/bin/python -u scripts/tracking_experiments.py run --phase1-dir outputs/phase1-extended \
    --configs D --proximity-threshold 0.10 --appearance-threshold 0.80 \
    --embeddings outputs/extended-osnet --output-dir outputs/extended-tracking
fi
if [[ -d outputs/extended-shape ]]; then
  .venv/bin/python scripts/extended_shape.py --verify
else
  .venv/bin/python -u scripts/extended_shape.py
fi
