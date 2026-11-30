#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 PART3_PID RUN_ROOT PROJECT_DATA_ROOT" >&2
  exit 2
fi

PART3_PID=$1
RUN_ROOT=$2
PROJECT_DATA_ROOT=$3
CODE_ROOT=/data/yuli/code/ACL_SeaHaze
MODEL=/data/yuli/models/qwen3.5-27b/81a287ca484a5e71148f5beb7f367bb5286d70f9
QUESTIONS=$PROJECT_DATA_ROOT/runs/s12/supp14-20261127-r1/t3_questions.jsonl
LOG_DIR=$PROJECT_DATA_ROOT/logs
OUT=$RUN_ROOT/r-preference-light

while kill -0 "$PART3_PID" 2>/dev/null; do
  sleep 60
done
sleep 5

if [[ ! -f "$RUN_ROOT/r/s20_r_metrics.json" ]]; then
  echo "Part 3 exited without s20_r_metrics.json" >&2
  exit 1
fi
if [[ $(date +%H%M) -ge 1715 ]]; then
  echo "after 17:15 hard stop; not starting Part 4 light" >&2
  exit 1
fi

cd "$CODE_ROOT"
source /data/yuli/envs/vllm/bin/activate
export PYTHONPATH="$CODE_ROOT:$CODE_ROOT/src"
GPU1_UUID="${ACL_GPU1_UUID:-GPU-95f7bed8-be93-501d-b266-59504ed186d8}"
export ACL_GPU1_UUID="$GPU1_UUID"
export CUDA_VISIBLE_DEVICES="$GPU1_UUID"

if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$GPU1_UUID"; then
  echo "GPU1 still has a compute process before light Part 4" >&2
  exit 1
fi

python -m scripts.s20_preferences_light \
  --questions "$QUESTIONS" \
  --model "$MODEL" \
  --out "$OUT" \
  > "$LOG_DIR/s20_addendum_part4_light.log" 2>&1 &
CHILD=$!
echo "$CHILD" > "$LOG_DIR/s20_addendum_part4_light.pid"
wait "$CHILD"

if [[ ! -f "$OUT/s20_light_pref_metrics.json" ]]; then
  echo "light Part 4 exited without metrics" >&2
  exit 1
fi

echo "S20 light Part 4 completed"
