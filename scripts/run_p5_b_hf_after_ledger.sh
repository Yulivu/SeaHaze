#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
items=/data/yuli/runs/p5/b/sample/p5_b_items_private.jsonl
detect=/data/yuli/runs/p5/b/detect/detections_private.jsonl
ledger=/data/yuli/runs/p5/b/ledger/behavior_rows_private.jsonl
out_root=/data/yuli/runs/p5/b/run
model=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0

while [[ ! -f "$ledger" ]]; do
  sleep 30
done

mkdir -p "$out_root"
pids=()
for shard in 0 1; do
  out="$out_root/shard$shard"
  mkdir -p "$out"
  (
    cd "$root"
    exec env CUDA_VISIBLE_DEVICES=1 \
      RESET_ALLOW_LOCAL_MODEL=1 \
      PYTHONPATH="$root:$root/src" \
      /data/yuli/envs/vllm/bin/python scripts/reset_p5_b_run.py \
        --items "$items" \
        --detections "$detect" \
        --ledger-rows "$ledger" \
        --model "$model" \
        --out "$out" \
        --shard-index "$shard" \
        --shard-count 2 \
        --max-new-tokens 48 \
        --execute
  ) > "$out/run.log" 2>&1 &
  pids+=("$!")
done
printf '%s\n' "${pids[@]}" > "$out_root/pids.txt"
wait
