#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
out=/data/yuli/runs/p5/core_checks_raw_history
model=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0

if [[ -e "$out/p5_raw_base_rate_metrics.json" ]]; then
  echo "refusing to overwrite completed raw-history base rate" >&2
  exit 3
fi
mkdir -p "$out"
cd "$root"
exec env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  PYTHONPATH="$root:$root/src" \
  /data/yuli/envs/vllm/bin/python scripts/reset_p5_raw_base_rate.py \
    --core-items /data/yuli/runs/p4/f2/final/reset_core_v2_private.jsonl \
    --original-items /data/yuli/runs/p4/f2/generate/reset_items_generated_private.jsonl \
    --model "$model" \
    --out "$out" \
    --types T3 T4 T6 \
    --per-cell 30 \
    --maximum-rate 0.10 \
    --seed 20261207 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.55 \
    --disable-thinking \
    --execute
