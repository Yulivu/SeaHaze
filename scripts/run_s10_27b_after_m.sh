#!/usr/bin/env bash
# Wait for stage M to finish, verify completeness, then start the 27B stage P queue.
set -euo pipefail

PROJECT=/data/yuli/projects/ACL_SeaHaze
M_PID_FILE="$PROJECT/logs/s10_m_r1.pid"
M_RESULTS="$PROJECT/runs/s10/m-r1/rules.jsonl"

while kill -0 "$(<"$M_PID_FILE")" 2>/dev/null; do
  sleep 30
done

rows=$(wc -l < "$M_RESULTS")
if [[ "$rows" -ne 360 ]]; then
  echo "stage M incomplete: $rows/360 rows; refusing to start 27B" >&2
  exit 3
fi

while true; do
  used=$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)
  if [[ "$used" -le 210000 ]]; then
    break
  fi
  sleep 60
done

exec bash /data/yuli/code/ACL_SeaHaze/scripts/run_s10_27b.sh full
