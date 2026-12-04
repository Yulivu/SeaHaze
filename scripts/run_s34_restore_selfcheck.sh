#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
ITEMS=/data/yuli/runs/s29/newdata-sealed-v1/s29_items-v1.jsonl
PROFILES=/data/yuli/runs/s30/final/profiles
SCORES=/data/yuli/runs/s30/final/j1_scores_private.jsonl
SPANS=/data/yuli/runs/s31/selection/auto_spans.json
STORED_NONE=/data/yuli/runs/s31/selection/rows
STORED_VSP=/data/yuli/runs/s35/dev2/rows
OUT=/data/yuli/runs/s34/restore-selfcheck
CODE_COMMIT=${S34_CODE_COMMIT:-$(git -C "$ROOT" rev-parse HEAD)}

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

if [[ ! -f "$OUT/s34_restore_selfcheck.json" ]]; then
  "$PY" -m scripts.s34_restore_selfcheck \
    --items "$ITEMS" \
    --profiles "$PROFILES" \
    --scores "$SCORES" \
    --spans "$SPANS" \
    --stored-none "$STORED_NONE" \
    --stored-vsp "$STORED_VSP" \
    --model "$MODEL" \
    --out "$OUT" \
    --code-commit "$CODE_COMMIT"
fi
