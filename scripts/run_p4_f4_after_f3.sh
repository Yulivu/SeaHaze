#!/usr/bin/env bash
set -euo pipefail

f3_pid_file=/data/yuli/runs/p4/f3/queue.pid
f2b_pid_file=/data/yuli/runs/p4/f2b/queue.pid

while [[ -f "$f2b_pid_file" ]]; do
  pid=$(cat "$f2b_pid_file")
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    break
  fi
  sleep 60
done

while [[ -f "$f3_pid_file" ]]; do
  pid=$(cat "$f3_pid_file")
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    break
  fi
  sleep 60
done

sleep 120
cd /data/yuli/code/ACL_SeaHaze
export CUDA_VISIBLE_DEVICES=1
export RESET_ALLOW_LOCAL_MODEL=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="/data/yuli/code/ACL_SeaHaze:/data/yuli/code/ACL_SeaHaze/src"
exec bash scripts/run_p4_f4_models.sh
