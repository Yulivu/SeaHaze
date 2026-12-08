#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
detect=/data/yuli/runs/p3/a/hf/detect_rest
pair=/data/yuli/runs/p3/b/full
out=/data/yuli/runs/p3/a/hf/v2_rest_hf

while [[ ! -f "$detect/s6_detection_metrics.json" ]]; do
  sleep 30
done
while [[ ! -f "$pair/pair_detection_metrics.json" ]]; do
  sleep 30
done

if [[ -f "$out/v2_hf_metrics.json" ]]; then
  exit 0
fi

mkdir -p "$out"
cd "$root"
env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="$root:$root/src:/app/.local/lib/python3.10/site-packages" \
  /usr/bin/python3 scripts/reset_p3_v2_hf.py \
    --items /data/yuli/runs/p3/a/dev_v2/v2_changed_rest_dev_private.jsonl \
    --detections "$detect/detections_private.jsonl" \
    --ledger-rows /data/yuli/runs/p1/q5/vllm_explicit_ledger/behavior_rows_private.jsonl \
    --model /data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
    --out "$out" \
    --execute
