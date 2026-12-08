#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
items=/data/yuli/runs/p3/a/dev_v2/v2_changed_dev_private.jsonl

run_model() {
  local name=$1
  local model=$2
  local util=$3
  local out="/data/yuli/runs/p3/a/vllm_dev/$name"
  if [[ -f "$out/behavior_metrics.json" ]]; then
    return
  fi
  mkdir -p "$out"
  cd "$root"
  env CUDA_VISIBLE_DEVICES=1 \
    RESET_ALLOW_LOCAL_MODEL=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="$root:$root/src" \
    /data/yuli/envs/vllm/bin/python scripts/reset_s6b_vllm.py \
      --items "$items" \
      --model "$model" \
      --conditions none latest \
      --max-model-len 32768 \
      --gpu-memory-utilization "$util" \
      --max-num-seqs 64 \
      --max-new-tokens 64 \
      --out "$out" \
      --execute
}

run_model gemma_final \
  /data/yuli/models/gemma-4-31b-it/842da3794eaa0b77d5f08bae87a17459d91ff475 \
  0.40
run_model mistral_final \
  /data/yuli/models/mistral-small-3.2-24b/95a6d26c4bfb886c58daf9d3f7332c857cb27b43 \
  0.32
