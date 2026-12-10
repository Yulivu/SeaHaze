#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
model=/data/yuli/models/qwen3-next-80b-a3b-instruct/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7
out=/data/yuli/runs/p8/a3/qwen3_next80b

if [[ -e "$out/p8_detection_metrics.json" ]]; then
  echo "refusing to overwrite completed P8 A3 run" >&2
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
    --gpu-memory-utilization 0.70 \
    --max-num-seqs 32 \
    --batch-size 32 \
    --execute
