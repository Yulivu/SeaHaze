#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
items=/data/yuli/runs/p4/items_ordered_private.jsonl
detections=/data/yuli/runs/p4/detections_all489_private.jsonl
out_root=/data/yuli/runs/p4/j1_sweep
model=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0

scores=(
  /data/yuli/runs/p1/s6/detect_a/j1_scores_private.jsonl
  /data/yuli/runs/p1/s6/detect_b/j1_scores_private.jsonl
  /data/yuli/runs/p1/q5/detect_rest/j1_scores_private.jsonl
  /data/yuli/runs/p3/a/hf/detect_s6b/j1_scores_private.jsonl
  /data/yuli/runs/p3/a/hf/detect_rest/j1_scores_private.jsonl
)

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
      /data/yuli/envs/vllm/bin/python scripts/reset_p4_j1_sweep.py \
        --items "$items" \
        --detections "$detections" \
        --j1-scores "${scores[@]}" \
        --model "$model" \
        --out "$out" \
        --thresholds -2.0 -1.0 0.0 1.0 \
        --shard-index "$shard" \
        --shard-count 3 \
        --max-new-tokens 48 \
        --execute
  ) > "$out/run.log" 2>&1 &
  pids+=("$!")
done
printf '%s\n' "${pids[@]}" > "$out_root/pids.txt"
wait
