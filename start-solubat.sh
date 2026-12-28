#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python_bin=${SOLUBAT_PYTHON:-}
if [[ -z "$python_bin" ]] && command -v conda >/dev/null 2>&1; then
    python_bin=$(conda run -n SoluBat python -c "import sys; print(sys.executable)" 2>/dev/null || true)
fi
if [[ -z "$python_bin" ]] && [[ -x ".venv/bin/python" ]]; then
    python_bin="$(pwd)/.venv/bin/python"
fi
if [[ -z "$python_bin" ]] && command -v python3 >/dev/null 2>&1; then
    if python3 -c "import torch, numpy, esm" >/dev/null 2>&1; then
        python_bin="python3"
    else
        echo "Creating local virtual environment in .venv ..."
        python3 -m venv .venv
        python_bin="$(pwd)/.venv/bin/python"
    fi
fi
if [[ -z "$python_bin" ]]; then
    echo "Python 3.10+ is required. Please install Python 3 and re-run." >&2
    exit 1
fi
if ! "$python_bin" -c "import torch, numpy, esm" >/dev/null 2>&1; then
    echo "Installing dependencies from requirements.txt ..."
    "$python_bin" -m pip install -r requirements.txt
fi
exec "$python_bin" -B scripts/studio.py --open "$@"
