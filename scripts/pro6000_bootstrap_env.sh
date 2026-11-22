#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_DATA:?PROJECT_DATA must be set}"

python3 -m venv "$PROJECT_DATA/envs/acl-seahaze"
source "$PROJECT_DATA/envs/acl-seahaze/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e "${CODE_ROOT:?CODE_ROOT must be set}[dev]"
python -c "import torch, transformers; print(torch.__version__, torch.version.cuda, transformers.__version__)"
