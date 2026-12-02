#!/usr/bin/env bash
# Runtime for the region-token image caption pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export PYTHONNOUSERSITE=1
mode="${1:-cuda}"
if [[ "$mode" != cuda && "$mode" != cpu ]]; then
  echo 'Usage: bash scripts/install_region_tokens.sh [cuda|cpu]' >&2
  exit 1
fi
index="https://download.pytorch.org/whl/cu124"
if [[ "$mode" == cpu ]]; then index="https://download.pytorch.org/whl/cpu"; fi
index="${REGION_TORCH_INDEX_URL:-$index}"
python3 -m venv .venv-region-tokens
.venv-region-tokens/bin/python -m pip install 'torch==2.6.0' 'torchvision==0.21.0' --index-url "$index"
.venv-region-tokens/bin/python -m pip install -r requirements-region-tokens.txt
.venv-region-tokens/bin/python -m pip install -e . --no-deps
.venv-region-tokens/bin/python -m pip check
.venv-region-tokens/bin/python -m pip freeze > requirements-region-tokens.runtime.lock.txt
echo 'Region-token runtime installed.'
