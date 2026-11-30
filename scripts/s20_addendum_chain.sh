#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 PROBE_PID PROBE_DIR PROJECT_DATA_ROOT" >&2
  exit 2
fi

PROBE_PID=$1
PROBE_DIR=$2
PROJECT_DATA_ROOT=$3
CODE_ROOT=/data/yuli/code/ACL_SeaHaze
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
QUESTIONS=$PROJECT_DATA_ROOT/runs/s12/supp14-20261127-r1/t3_questions.jsonl
NATURAL_RAW=$PROJECT_DATA_ROOT/runs/s18/s18-20261127-b-r1/s18_b_natural_private.jsonl
SECTION4_RAW=$PROJECT_DATA_ROOT/runs/s16/s16-20261127-s34-r1/s16_section4_raw.jsonl
SECTION4_METRICS=$PROJECT_DATA_ROOT/runs/s16/s16-20261127-s34-r1/s16_section4_metrics.json
SECTION2_METRICS=$PROJECT_DATA_ROOT/runs/s16/s16-20261127-r5/s16_section2_metrics.json
DETECT_DIR=$PROJECT_DATA_ROOT/runs/s20/s20-20261128-r1/detect
LOG_DIR=$PROJECT_DATA_ROOT/logs
RUN_ROOT=$(dirname "$PROBE_DIR")
PART3_OUT=$RUN_ROOT/r
PART4_OUT=$RUN_ROOT/r-preferences

mkdir -p "$LOG_DIR"
cd "$CODE_ROOT"
source /data/yuli/envs/vllm/bin/activate
export PYTHONPATH="$CODE_ROOT:$CODE_ROOT/src"
GPU1_UUID="${ACL_GPU1_UUID:-GPU-95f7bed8-be93-501d-b266-59504ed186d8}"
export ACL_GPU1_UUID="$GPU1_UUID"
export CUDA_VISIBLE_DEVICES="$GPU1_UUID"

while kill -0 "$PROBE_PID" 2>/dev/null; do
  sleep 60
done

sleep 5
if [[ ! -f "$PROBE_DIR/s20_probe_metrics.json" ]]; then
  echo "probe exited without s20_probe_metrics.json" >&2
  exit 1
fi

if [[ $(awk '/MemAvailable/ {print $2}' /proc/meminfo) -lt 100000000 ]]; then
  echo "less than 100 GB MemAvailable before Part 3" >&2
  exit 1
fi

if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$GPU1_UUID"; then
  echo "GPU1 still has a compute process before Part 3" >&2
  exit 1
fi

python -m scripts.s20_lookback_run \
  --questions "$QUESTIONS" \
  --natural-raw "$NATURAL_RAW" \
  --section4-raw "$SECTION4_RAW" \
  --section4-metrics "$SECTION4_METRICS" \
  --section2-metrics "$SECTION2_METRICS" \
  --detect-dir "$DETECT_DIR" \
  --probe-dir "$PROBE_DIR" \
  --model "$MODEL" \
  --out "$PART3_OUT" \
  > "$LOG_DIR/s20_addendum_part3.log" 2>&1 &
PART3_PID=$!
echo "$PART3_PID" > "$LOG_DIR/s20_addendum_part3.pid"
wait "$PART3_PID"

if [[ ! -f "$PART3_OUT/s20_r_metrics.json" ]]; then
  echo "Part 3 exited without s20_r_metrics.json" >&2
  exit 1
fi

if [[ $(awk '/MemAvailable/ {print $2}' /proc/meminfo) -lt 100000000 ]]; then
  echo "less than 100 GB MemAvailable before Part 4" >&2
  exit 1
fi

if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$GPU1_UUID"; then
  echo "GPU1 still has a compute process before Part 4" >&2
  exit 1
fi

python -m scripts.s20_lookback_preferences \
  --questions "$QUESTIONS" \
  --section2-metrics "$SECTION2_METRICS" \
  --probe-dir "$PROBE_DIR" \
  --model "$MODEL" \
  --out "$PART4_OUT" \
  > "$LOG_DIR/s20_addendum_part4.log" 2>&1 &
PART4_PID=$!
echo "$PART4_PID" > "$LOG_DIR/s20_addendum_part4.pid"
wait "$PART4_PID"

if [[ ! -f "$PART4_OUT/s20_r_pref_metrics.json" ]]; then
  echo "Part 4 exited without s20_r_pref_metrics.json" >&2
  exit 1
fi

echo "S20 addendum GPU chain completed"
