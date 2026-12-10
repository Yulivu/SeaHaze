#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
model=/data/yuli/models/mistral-small-3.2-24b/95a6d26c4bfb886c58daf9d3f7332c857cb27b43
out=${P8_OUT:-/data/yuli/runs/p8/b/mistral_v2}

if [[ -e "$out/p8_cross_family_metrics.json" ]]; then
  echo "refusing to overwrite completed Mistral P8 B run" >&2
  exit 3
fi
mkdir -p "$out"
cd "$root"
env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  PYTHONPATH="$root:$root/src" \
  /data/yuli/envs/vllm/bin/python scripts/reset_p8_cross_family.py \
    --items /data/yuli/runs/p4/items_ordered_private.jsonl \
    --detections /data/yuli/runs/p4/detections_all489_private.jsonl \
    --model "$model" \
    --out "$out" \
    --head-discovery-items 16 \
    --max-new-tokens 64 \
    --execute

env PYTHONPATH="$root:$root/src:$root/scripts" \
  /data/yuli/envs/vllm/bin/python scripts/reset_p8_behavior_report.py \
    --items /data/yuli/runs/p4/items_ordered_private.jsonl \
    --phrase-table data/reset/phrase_table_draft_v1.json \
    --model mistral="$out/p8_cross_family_rows_private.jsonl" \
    --conditions none latest v4-given v-steer-given-whole v4-auto v4-random-20261209 \
    --pair v4-given:none \
    --pair latest:none \
    --pair v4-auto:none \
    --pair v-steer-given-whole:none \
    --pair v4-random-20261209:none \
    --pair v4-given:v-steer-given-whole \
    --out "$out/report"
