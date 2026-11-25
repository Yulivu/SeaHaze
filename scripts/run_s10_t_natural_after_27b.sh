#!/usr/bin/env bash
# Start section 5.2 after the chained M -> 27B process exits.
set -euo pipefail

PROJECT=/data/yuli/projects/ACL_SeaHaze
PID_FILE="${S10_PREVIOUS_PID_FILE:-$PROJECT/logs/s10_27b_r1.pid}"

while kill -0 "$(<"$PID_FILE")" 2>/dev/null; do
  sleep 30
done

exec bash /data/yuli/code/ACL_SeaHaze/scripts/run_s10_t_natural.sh
