#!/usr/bin/env bash
set -euo pipefail

pids_file=/data/yuli/runs/p5/b/run/pids.txt
while [[ ! -f "$pids_file" ]]; do
  sleep 60
done
while read -r pid; do
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
  done
done < "$pids_file"

sleep 120
cd /data/yuli/code/ACL_SeaHaze
exec bash scripts/run_p5_core_checks.sh
