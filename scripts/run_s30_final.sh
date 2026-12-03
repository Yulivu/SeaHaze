#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
ITEMS=/data/yuli/runs/s29/newdata-sealed-v1/s29_items-v1.jsonl
OUT=/data/yuli/runs/s30/final

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
"$PY" -m scripts.s30_final \
  --items "$ITEMS" \
  --detections "$OUT/detections_private.jsonl" \
  --cicm-grid /data/yuli/runs/s30/dev-v2/s30_cicm_grid_metrics.json \
  --head-selection /data/yuli/runs/s29/dev/cicm_head_selection.json \
  --model "$MODEL" \
  --out "$OUT"
