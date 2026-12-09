#!/usr/bin/env bash
set -euo pipefail

given_pids=/data/yuli/runs/p4/given_compare/pids.txt
while [[ ! -f "$given_pids" ]]; do
  sleep 60
done
while read -r pid; do
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
  done
done < "$given_pids"

sleep 120
cd /data/yuli/code/ACL_SeaHaze
exec bash scripts/run_p4_j1_sweep_shards.sh
