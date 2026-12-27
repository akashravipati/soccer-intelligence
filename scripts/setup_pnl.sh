#!/bin/bash
# Run from the project root. Keep packages, source, and release assets local.
set -euo pipefail
export UV_CACHE_DIR="$PWD/.cache/uv"
envdir=outputs/pnl-env
if [[ ! -x "$envdir/bin/python" ]]; then
    uv venv --python .venv/bin/python "$envdir"
fi
uv pip install --python "$envdir/bin/python" -r configs/pnl-requirements.txt
uv pip check --python "$envdir/bin/python"
"$envdir/bin/python" scripts/pnl_model.py
