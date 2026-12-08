#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
out=/data/yuli/runs/p3/a/v2_inst

while true; do
  if [[ -f /data/yuli/runs/p3/s11b/s11b_metrics.json ]] \
    || [[ -f /data/yuli/runs/p3/s12_whole/vsteer_metrics.json ]] \
    || [[ -f /data/yuli/runs/p3/a/v2_vsteer/vsteer_metrics.json ]]; then
    break
  fi
  sleep 30
done
sleep 30

if [[ -f "$out/s6b_metrics.json" ]]; then
  exit 0
fi

mkdir -p "$out"
cd "$root"
env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="$root:$root/src:/app/.local/lib/python3.10/site-packages" \
  /usr/bin/python3 scripts/reset_s6b_hf.py \
    --items /data/yuli/runs/p3/a/dev_v2/v2_changed_dev_private.jsonl \
    --detections /data/yuli/runs/p3/a/dev_v2/v2_changed_dev_detections_private.jsonl \
    --none-rows /data/yuli/runs/p3/a/vllm_dev/qwen/behavior_rows_private.jsonl \
    --model /data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
    --conditions InstABoost-auto \
    --max-new-tokens 48 \
    --out "$out" \
    --execute
