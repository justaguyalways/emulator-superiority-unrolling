#!/bin/bash
# Run once on a fresh Ubuntu 24.04 machine, from the copied repository:  bash cloud/remote_setup.sh
# Builds a Python 3.12 environment with exactly the package versions of the laptop environment
# (cloud/requirements-lock.txt) and writes the machine's ampmix_local.env.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v uv > /dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 "$HOME/emusup-venv"
uv pip install --python "$HOME/emusup-venv/bin/python" -r cloud/requirements-lock.txt
cp cloud/remote_local.env ampmix_local.env
source ampmix_local.env
mkdir -p "$EMUSUP_RUNS_DIR" "$AMPMIX_LOG_DIR"
"$AMPMIX_PYTHON" -c "import jax, equinox, exponax, trainax, apebench; print('jax', jax.__version__, jax.devices())"
nproc; free -g | head -2
