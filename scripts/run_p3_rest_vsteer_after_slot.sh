#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
base=/data/yuli/runs/p3/second/rest
out="$base/vsteer"

while true; do
  if [[ -f "$base/cicm/s6b_cicm_metrics.json" ]] \
    || [[ -f "$base/rewrite/s6b_rewrite_metrics.json" ]] \
    || [[ -f "$base/methods/s6b_metrics.json" ]]; then
    break
  fi
  sleep 30
done

if [[ -f "$out/vsteer_metrics.json" ]]; then
  exit 0
fi

mkdir -p "$out"
cp /data/yuli/runs/p1/s12/full/head_selection.json "$out/head_selection.json"
cd "$root"
env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="$root:$root/src:/app/.local/lib/python3.10/site-packages" \
  /usr/bin/python3 scripts/s12_vsteer.py \
    --discovery-items /data/yuli/runs/p1/q5/items/q5_remaining_items_private.jsonl \
    --items /data/yuli/runs/p1/q5/items/q5_remaining_items_private.jsonl \
    --model /data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
    --out "$out" \
    --max-new-tokens 48 \
    --execute
