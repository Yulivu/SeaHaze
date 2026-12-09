#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
run_root=/data/yuli/runs/p5/b/run
report_root=/data/yuli/runs/p5/b/report
pids_file="$run_root/pids.txt"

while [[ ! -f "$pids_file" ]]; do
  sleep 60
done
while read -r pid; do
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
  done
done < "$pids_file"

mkdir -p "$report_root"
cd "$root"
exec env PYTHONPATH="$root:$root/src:$root/scripts" \
  /data/yuli/envs/vllm/bin/python scripts/reset_p5_b_report.py \
    --items /data/yuli/runs/p5/b/sample/p5_b_items_private.jsonl \
    --responses "$run_root/shard0/p5_b_rows_private.jsonl" \
    --responses "$run_root/shard1/p5_b_rows_private.jsonl" \
    --phrase-table data/reset/phrase_table_draft_v1.json \
    --dev-report /data/yuli/runs/p4/main/report/p4_main_report.json \
    --out "$report_root"
