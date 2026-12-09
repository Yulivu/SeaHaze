#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
items=/data/yuli/runs/p4/f2/final/reset_core_v2_private.jsonl
out=/data/yuli/runs/p5/core_checks
model=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
gemma=/data/yuli/models/gemma-4-31b-it/842da3794eaa0b77d5f08bae87a17459d91ff475

mkdir -p "$out"
cd "$root"
env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  PYTHONPATH="$root:$root/src" \
  /data/yuli/envs/vllm/bin/python scripts/reset_s4_base_rate.py \
    --items "$items" \
    --model "$model" \
    --out "$out/base" \
    --per-cell 30 \
    --maximum-rate 0.10 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.55 \
    --disable-thinking \
    --execute

env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  PYTHONPATH="$root:$root/src" \
  /data/yuli/envs/vllm/bin/python scripts/reset_s4_judges.py \
    --items "$items" \
    --model "$model" \
    --model-name qwen \
    --out "$out/judge_qwen" \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.55 \
    --include-all-generated \
    --threshold -2.0 \
    --disable-thinking \
    --execute

env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  PYTHONPATH="$root:$root/src" \
  /data/yuli/envs/vllm/bin/python scripts/reset_s4_judges.py \
    --items "$items" \
    --model "$gemma" \
    --model-name gemma \
    --out "$out/judge_gemma" \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.55 \
    --include-all-generated \
    --threshold -2.0 \
    --execute

env PYTHONPATH="$root:$root/src" \
  /data/yuli/envs/vllm/bin/python scripts/reset_p5_core_checks_report.py \
    --items "$items" \
    --base-metrics "$out/base/s4_base_rate_metrics.json" \
    --judge qwen="$out/judge_qwen" \
    --judge gemma="$out/judge_gemma" \
    --include-all-generated \
    --out "$out/report"
