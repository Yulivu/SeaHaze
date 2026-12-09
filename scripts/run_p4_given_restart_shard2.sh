#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
items=/data/yuli/runs/p4/items_ordered_private.jsonl
out=/data/yuli/runs/p4/given_compare/shard2
model=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
pids_file=/data/yuli/runs/p4/given_compare/pids.txt

while read -r pid; do
  if [[ "$pid" != "464262" ]]; then
    while kill -0 "$pid" 2>/dev/null; do
      sleep 30
    done
  fi
done < "$pids_file"

mkdir -p "$out"
cd "$root"
exec env CUDA_VISIBLE_DEVICES=1 \
  RESET_ALLOW_LOCAL_MODEL=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH="$root:$root/src" \
  /data/yuli/envs/vllm/bin/python scripts/reset_p4_given_compare.py \
    --items "$items" \
    --model "$model" \
    --head-selection /data/yuli/runs/p1/s12/full/head_selection.json \
    --cicm-ranking /data/yuli/runs/s29/dev/cicm_head_selection.json \
    --cicm-heads 128 \
    --out "$out" \
    --shard-index 2 \
    --shard-count 3 \
    --max-new-tokens 48 \
    --execute
