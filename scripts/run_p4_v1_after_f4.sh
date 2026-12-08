#!/usr/bin/env bash
set -euo pipefail

while pgrep -f "scripts/run_p4_f4_models.sh" >/dev/null 2>&1; do
  sleep 60
done

sleep 120
cd /data/yuli/code/ACL_SeaHaze
exec bash scripts/run_p4_v1_shards.sh
