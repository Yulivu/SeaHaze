#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
items=/data/yuli/runs/p4/items_ordered_private.jsonl
out_root=/data/yuli/runs/p4/given_compare
model=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0

mkdir -p "$out_root"
pids=()
for shard in 0 1 2; do
  out="$out_root/shard$shard"
  mkdir -p "$out"
  (
    cd "$root"
    exec env CUDA_VISIBLE_DEVICES=1 \
      RESET_ALLOW_LOCAL_MODEL=1 \
      PYTHONPATH="$root:$root/src" \
      /data/yuli/envs/vllm/bin/python scripts/reset_p4_given_compare.py \
        --items "$items" \
        --model "$model" \
        --head-selection /data/yuli/runs/p1/s12/full/head_selection.json \
        --cicm-ranking /data/yuli/runs/s29/dev/cicm_head_selection.json \
        --cicm-heads 128 \
        --out "$out" \
        --shard-index "$shard" \
        --shard-count 3 \
        --max-new-tokens 48 \
        --execute
  ) > "$out/run.log" 2>&1 &
  pids+=("$!")
done
printf '%s\n' "${pids[@]}" > "$out_root/pids.txt"
wait
