#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_BIN="${CONDA_BIN:-/opt/miniforge3/bin/conda}"
MAMBA_BIN="${MAMBA_BIN:-/opt/miniforge3/bin/mamba}"
ENV_NAME="${FMOE_FIG_ENV:-FMoE}"

if [[ -x "$MAMBA_BIN" ]]; then
  "$MAMBA_BIN" run -n "$ENV_NAME" python "$ROOT_DIR/codes/new_gen.py" --out-dir "$ROOT_DIR/new_figures_gen"
elif [[ -x "$CONDA_BIN" ]]; then
  "$CONDA_BIN" run -n "$ENV_NAME" python "$ROOT_DIR/codes/new_gen.py" --out-dir "$ROOT_DIR/new_figures_gen"
else
  echo "Could not find conda/mamba. Set CONDA_BIN or MAMBA_BIN." >&2
  exit 1
fi
