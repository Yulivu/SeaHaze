#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
scan=/data/yuli/runs/p3/k
items=/data/yuli/runs/p1/s6/select_b/s6b_items_private.jsonl
none_rows=/data/yuli/runs/p1/s5/qwen_v3/behavior_rows_private.jsonl
model=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0

while [[ ! -f "$scan/k_scan_metrics.json" ]]; do
  sleep 30
done

for k in 4 8; do
  out="$scan/v4_k$k"
  if [[ -f "$out/s6b_metrics.json" ]]; then
    continue
  fi
  cd "$root"
  env CUDA_VISIBLE_DEVICES=1 \
    RESET_ALLOW_LOCAL_MODEL=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="$root:$root/src:/app/.local/lib/python3.10/site-packages" \
    /usr/bin/python3 scripts/reset_s6b_hf.py \
      --items "$items" \
      --detections "$scan/k$k/detections_private.jsonl" \
      --none-rows "$none_rows" \
      --model "$model" \
      --conditions v4-auto \
      --max-new-tokens 48 \
      --out "$out" \
      --execute
done
