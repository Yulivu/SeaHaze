#!/usr/bin/env bash
set -uo pipefail

root=/data/yuli/code/ACL_SeaHaze
items=/data/yuli/runs/p4/f2/final/reset_core_v2_private.jsonl
run_root=/data/yuli/runs/p4/f2b

run_model() {
  local name=$1
  local model=$2
  local disable_thinking=$3
  local out="$run_root/$name"
  local attempt=1
  local -a utils=(0.38 0.32 0.26)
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
      local -a extra=()
      if [[ "$disable_thinking" == "1" ]]; then
        extra+=(--disable-thinking)
      fi
      env CUDA_VISIBLE_DEVICES=1 \
        RESET_ALLOW_LOCAL_MODEL=1 \
        HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 \
        PYTHONPATH="$root:$root/src" \
        /data/yuli/envs/vllm/bin/python scripts/reset_s5_run.py \
          --items "$items" \
          --model "$model" \
          --conditions none latest \
          --max-model-len 32768 \
          --gpu-memory-utilization "$util" \
          --max-num-seqs 64 \
          --max-new-tokens 64 \
          --out "$out" \
          "${extra[@]}" \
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

run_model qwen \
  /data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0 \
  1
run_model gemma \
  /data/yuli/models/gemma-4-31b-it/842da3794eaa0b77d5f08bae87a17459d91ff475 \
  0
run_model mistral \
  /data/yuli/models/mistral-small-3.2-24b/95a6d26c4bfb886c58daf9d3f7332c857cb27b43 \
  0
