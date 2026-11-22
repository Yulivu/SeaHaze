#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_DATA:?PROJECT_DATA must be set}"
: "${PATCHKV_ROOT:?PATCHKV_ROOT must be set}"
: "${OWNER_MODEL_PATH:?OWNER_MODEL_PATH must be set}"
: "${CUDA_VISIBLE_DEVICES:?CUDA_VISIBLE_DEVICES must be set to an allowed GPU UUID}"

RUN_ROOT="$PROJECT_DATA/runs/stage_b/official_squad_100"
mkdir -p "$RUN_ROOT"

cd "$PATCHKV_ROOT"
python eval.py \
  -m "$OWNER_MODEL_PATH" \
  -d squad \
  --baseline kvzip \
  --patch \
  --patch_data joint \
  --num 100 \
  --ratios 0 \
  --result_root "$RUN_ROOT/results"

python -m results.parse "$RUN_ROOT/results" | tee "$RUN_ROOT/official_parse.log"
