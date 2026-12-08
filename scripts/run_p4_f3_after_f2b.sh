#!/usr/bin/env bash
set -euo pipefail

f2b_pid_file=/data/yuli/runs/p4/f2b/queue.pid
f2b_log=/data/yuli/runs/p4/f2b/queue.log
root=/data/yuli/code/ACL_SeaHaze
mkdir -p /data/yuli/runs/p4/f3
printf '%s\n' "$$" > /data/yuli/runs/p4/f3/queue.pid

while [[ -f "$f2b_pid_file" ]]; do
  pid=$(cat "$f2b_pid_file")
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    break
  fi
  sleep 60
done

if ! grep -q "complete mistral" "$f2b_log" && ! grep -q "failed mistral" "$f2b_log"; then
  sleep 120
fi

cd "$root"
export CUDA_VISIBLE_DEVICES=1
export RESET_ALLOW_LOCAL_MODEL=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$root:$root/src"
exec bash scripts/run_p4_f3_models.sh
