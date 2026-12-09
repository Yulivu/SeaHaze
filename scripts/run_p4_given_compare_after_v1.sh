#!/usr/bin/env bash
set -euo pipefail

while pgrep -f "scripts/reset_p4_main.py.*--out /data/yuli/runs/p4/v1/main" >/dev/null 2>&1; do
  sleep 60
done

sleep 120
cd /data/yuli/code/ACL_SeaHaze
exec bash scripts/run_p4_given_compare_shards.sh
