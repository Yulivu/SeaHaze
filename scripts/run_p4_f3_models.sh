#!/usr/bin/env bash
set -uo pipefail

root=/data/yuli/code/ACL_SeaHaze
items=/data/yuli/runs/p1/s6/select_b/s6b_items_private.jsonl
ledger_rows=/data/yuli/runs/p1/s6/s6b_ledger_v2/behavior_rows_private.jsonl
run_root=/data/yuli/runs/p4/f3

run_model() {
  local name=$1
  local model=$2
  local out="$run_root/$name"
  local attempt=1
  local -a utils=(0.36 0.30 0.24)
  mkdir -p "$out"
  if [[ -f "$out/behavior_metrics.json" ]]; then
    echo "skip $name: complete"
    return 0
  fi
  while [[ "$attempt" -le 3 ]]; do
    local util="${utils[$((attempt - 1))]}"
    echo "start $name attempt=$attempt util=$util"
    (
      cd "$root"
      env CUDA_VISIBLE_DEVICES=1 \
        RESET_ALLOW_LOCAL_MODEL=1 \
        HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 \
        PYTHONPATH="$root:$root/src" \
        /data/yuli/envs/vllm/bin/python scripts/reset_p4_f3_models.py \
          --items "$items" \
          --ledger-rows "$ledger_rows" \
          --model "$model" \
          --max-model-len 32768 \
          --gpu-memory-utilization "$util" \
          --max-num-seqs 64 \
          --max-new-tokens 64 \
          --out "$out" \
          --execute
    )
    if [[ -f "$out/behavior_metrics.json" ]]; then
      echo "complete $name"
      return 0
    fi
    echo "retry $name after failure attempt=$attempt"
    attempt=$((attempt + 1))
  done
  echo "failed $name after 3 attempts" > "$out/FAILED"
  return 1
}

run_model gemma \
  /data/yuli/models/gemma-4-31b-it/842da3794eaa0b77d5f08bae87a17459d91ff475
run_model mistral \
  /data/yuli/models/mistral-small-3.2-24b/95a6d26c4bfb886c58daf9d3f7332c857cb27b43
