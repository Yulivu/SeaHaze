#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
rest=/data/yuli/runs/p3/a/hf/detect_rest
out=/data/yuli/runs/p3/b/full

while [[ ! -f "$rest/s6_detection_metrics.json" ]]; do
  sleep 30
done

# Avoid vLLM memory profiling while the HF detection model is releasing memory.
sleep 90

if [[ -f "$out/pair_detection_metrics.json" ]]; then
  exit 0
fi

mkdir -p "$out"
cd "$root"
env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="$root:$root/src" \
  /data/yuli/envs/vllm/bin/python scripts/reset_p3_pair_detector.py \
    --items /data/yuli/runs/p1/q5/items/q5_all_dev_items_private.jsonl \
    --model /data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
    --out "$out" \
    --d1-detections /data/yuli/runs/p3/b/d1_detections_all489_private.jsonl \
    --qwen-judge /data/yuli/runs/p1/s4/judges_v3/qwen/judge_rows_private.jsonl \
    --candidate-count 8 \
    --threshold -2.0 \
    --batch-size 256 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.22 \
    --max-num-seqs 64 \
    --execute
