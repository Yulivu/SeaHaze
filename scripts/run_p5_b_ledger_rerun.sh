#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
items=/data/yuli/runs/p5/b/sample/p5_b_items_private.jsonl
out=/data/yuli/runs/p5/b/ledger_no_think
model=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0

if [[ -e "$out/behavior_metrics.json" ]]; then
  echo "refusing to overwrite completed ledger rerun" >&2
  exit 3
fi
mkdir -p "$out"
cd "$root"
exec env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  PYTHONPATH="$root:$root/src" \
  /data/yuli/envs/vllm/bin/python scripts/reset_s6b_vllm.py \
    --items "$items" \
    --model "$model" \
    --conditions ledger \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.55 \
    --max-num-seqs 64 \
    --max-new-tokens 48 \
    --disable-thinking \
    --out "$out" \
    --execute
