#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
out=/data/yuli/runs/p8/a/qwen_v2
model=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0

if [[ -e "$out/p8_detection_metrics.json" ]]; then
  echo "refusing to overwrite completed P8 A1/A2 v2 run" >&2
  exit 3
fi
mkdir -p "$out"
: > "$out/empty_stage_a.jsonl"
cd "$root"
exec env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  PYTHONPATH="$root:$root/src" \
  /data/yuli/envs/vllm/bin/python scripts/reset_p8_detection.py \
    --items /data/yuli/runs/p4/items_ordered_private.jsonl \
    --model "$model" \
    --stage-a "$out/empty_stage_a.jsonl" \
    --ignore-existing-stage-a \
    --d1 /data/yuli/runs/p4/detections_all489_private.jsonl \
    --qwen-judge /data/yuli/runs/p1/s4/judges_v3/qwen/judge_rows_private.jsonl \
    --out "$out" \
    --method both \
    --max-model-len 40960 \
    --gpu-memory-utilization 0.55 \
    --max-num-seqs 64 \
    --batch-size 64 \
    --execute
