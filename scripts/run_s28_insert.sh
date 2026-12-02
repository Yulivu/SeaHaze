#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
RUN27=/data/yuli/runs/s26/s27/rerun
RUN28=/data/yuli/runs/s28
LOCK="$RUN28/insert.lock"
LOG="$RUN28/insert.log"

mkdir -p "$RUN28"
exec 9>"$LOCK"
if ! flock -n 9; then
  exit 0
fi

while true; do
  if [[ -f "$RUN27/s27_stop_after_midterm.json" ]]; then
    if ! pgrep -f "scripts[.]s27_rerun .*--out $RUN27" >/dev/null; then
      break
    fi
  fi
  sleep 20
done

if [[ ! -f "$RUN27/s27_midterm.json" ]]; then
  echo "missing s27_midterm.json" >&2
  exit 1
fi

if find /data/yuli/runs/s26/state -maxdepth 1 -name '*STOP*' -print -quit | grep -q .; then
  echo "STOP marker present; not starting S28 or resuming S27" >&2
  exit 1
fi

S28_OUT=/data/yuli/runs/s28/gpu-smoke S28_SMOKE=1 \
  bash "$ROOT/scripts/run_s28_gpu.sh"
bash "$ROOT/scripts/run_s28_gpu.sh"

if [[ ! -f "$RUN28/gpu-r1/s28_gpu_metrics.json" ]]; then
  echo "S28 metrics missing after run" >&2
  exit 1
fi
date -u +%Y-%m-%dT%H:%M:%SZ > "$RUN28/gpu-r1/.done"

setsid bash -lc "
  cd $ROOT
  export CUDA_VISIBLE_DEVICES=1
  export PYTHONPATH=$ROOT:$ROOT/src
  bash $ROOT/scripts/run_s27_rerun.sh
  if [[ -f $RUN27/s27_rerun_metrics.json ]]; then
    touch /data/yuli/runs/s26/state/27C-auto-rerun.done
  fi
" >> /data/yuli/runs/s26/state/27C-auto-rerun.log 2>&1 < /dev/null &

echo "$!" > "$RUN28/gpu-r1/s27_resume.pid"
