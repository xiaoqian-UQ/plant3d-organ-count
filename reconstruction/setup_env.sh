#!/bin/bash
# One-time setup of the reconstruction environment (needs internet):   bash setup_env.sh [env_prefix]
# Creates a conda env with COLMAP 4.2.1 (CUDA build, as used for the published results) + Python packages.
# If the solver fails, recreate the exact environment instead:
#   conda create -p <prefix> --file env_colmap_explicit_linux64.txt
# COLMAP downloads the LightGlue model on first use; on compute nodes without internet, run one matching job
# on a login node first (or copy ~/.cache/colmap/*-sift-lightglue.onnx).
set -euo pipefail
ENV_PREFIX=${1:-$PWD/env_colmap}
CONDA=$(command -v mamba || command -v conda) || { echo "no conda/mamba found - install Miniforge first"; exit 1; }
$CONDA create -y -p "$ENV_PREFIX" -c conda-forge --override-channels \
  python=3.12 "colmap=4.2.1=cuda*" "cuda-version=12.9" numpy scipy pillow matplotlib
"$ENV_PREFIX/bin/colmap" help 2>&1 | head -2
"$ENV_PREFIX/bin/python" -c "import numpy, scipy, PIL, matplotlib; print('python ok')"
echo "env ready: export COLMAP=$ENV_PREFIX/bin/colmap PY=$ENV_PREFIX/bin/python"
