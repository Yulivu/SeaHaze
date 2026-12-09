#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
items=/data/yuli/runs/p5/b/sample_design_filter/items_design_valid_private.jsonl
detect=/data/yuli/runs/p5/b/detect/detections_private.jsonl
ledger=/data/yuli/runs/p5/b/ledger_no_think/behavior_rows_private.jsonl
out_root=/data/yuli/runs/p5/b/run_valid_v2
report_root=/data/yuli/runs/p5/b/report_valid_v2
model=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0

if [[ -e "$report_root/p5_b_report.json" ]]; then
  echo "refusing to overwrite completed valid P5 B report" >&2
  exit 3
fi
mkdir -p "$out_root"
cd "$root"
pids=()
for shard in 0 1; do
  out="$out_root/shard$shard"
  mkdir -p "$out"
  (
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

mkdir -p "$report_root"
exec env PYTHONPATH="$root:$root/src:$root/scripts" \
  /data/yuli/envs/vllm/bin/python scripts/reset_p5_b_report.py \
    --items "$items" \
    --responses "$out_root/shard0/p5_b_rows_private.jsonl" \
    --responses "$out_root/shard1/p5_b_rows_private.jsonl" \
    --phrase-table data/reset/phrase_table_draft_v1.json \
    --dev-report /data/yuli/runs/p4/main/report/p4_main_report.json \
    --out "$report_root"
