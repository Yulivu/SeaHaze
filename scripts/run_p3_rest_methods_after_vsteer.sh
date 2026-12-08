#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
base=/data/yuli/runs/p3/second/rest

while [[ ! -f "$base/vsteer/vsteer_metrics.json" ]]; do
  sleep 30
done
sleep 30

if [[ -f "$base/methods/s6b_metrics.json" ]]; then
  exit 0
fi

cd "$root"
env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="$root:$root/src:/app/.local/lib/python3.10/site-packages" \
  /usr/bin/python3 scripts/reset_s6b_hf.py \
    --items /data/yuli/runs/p1/q5/items/q5_remaining_items_private.jsonl \
    --detections /data/yuli/runs/p1/q5/detect_rest/detections_private.jsonl \
    --none-rows /data/yuli/runs/p1/s5/qwen_v3/behavior_rows_private.jsonl \
    --model /data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
    --conditions VS-inf InstABoost-auto \
    --max-new-tokens 48 \
    --out "$base/methods" \
    --execute
