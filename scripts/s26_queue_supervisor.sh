#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
RUN=/data/yuli/runs/s26/queue
PYTHON=/data/yuli/envs/vllm/bin/python

if [[ -f "$RUN/beat.json" ]] && grep -q '"ALL_DONE"' "$RUN/beat.json"; then
  exit 0
fi

mkdir -p "$RUN"
nohup setsid flock -n "$RUN/queue.lock" \
  "$PYTHON" "$ROOT/scripts/s26_queue.py" \
  "$RUN/queue.json" "$RUN/state.json" "$RUN/queue.lock" \
  "$RUN/beat.json" 2400 \
  >>"$RUN/supervisor.log" 2>&1 &
