#!/usr/bin/env bash
# Start section 5.1 after the section 5.2 process exits.
set -euo pipefail

PROJECT=/data/yuli/projects/ACL_SeaHaze
PID_FILE="$PROJECT/logs/s10_t_natural_after_27b.pid"

while kill -0 "$(<"$PID_FILE")" 2>/dev/null; do
  sleep 30
done

exec bash /data/yuli/code/ACL_SeaHaze/scripts/run_s10_t_ledger.sh
