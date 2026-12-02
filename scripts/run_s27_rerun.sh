#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
Q=/data/yuli/projects/ACL_SeaHaze/runs/s12/supp14-20261127-r1/t3_questions.jsonl
N=/data/yuli/projects/ACL_SeaHaze/runs/s18/s18-20261127-b-r1/s18_b_natural_private.jsonl
DETECT=/data/yuli/projects/ACL_SeaHaze/runs/s20/s20-20261128-r1/detect
S4RAW=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-s34-r1/s16_section4_raw.jsonl
S4M=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-s34-r1/s16_section4_metrics.json
S2M=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-r5/s16_section2_metrics.json
SELECT=/data/yuli/runs/s26/s27/select
AUTO=/data/yuli/runs/s26/auto38/detect
OUT=/data/yuli/runs/s26/s27/rerun
SMOKE=/data/yuli/runs/s26/s27/rerun-smoke

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT" "$SMOKE"

STOP_ARGS=()
if [[ "${S27_STOP_AFTER_MIDTERM:-0}" == "1" ]]; then
  STOP_ARGS+=(--stop-after-midterm)
fi

if [[ ! -f "$SMOKE/s27_rerun_metrics.json" ]]; then
  "$PY" -m scripts.s27_rerun \
    --questions "$Q" \
    --natural-raw "$N" \
    --detect-dir "$DETECT" \
    --section4-raw "$S4RAW" \
    --section4-metrics "$S4M" \
    --section2-metrics "$S2M" \
    --detections "$SELECT/selected_detections_private.jsonl" \
    --selection "$SELECT/s27_selection.json" \
    --y-selection /data/yuli/runs/s26/d16/y_selection.json \
    --headset "$AUTO/headset_selection.json" \
    --model "$MODEL" \
    --out "$SMOKE" \
    --smoke-one-per-group \
    "${STOP_ARGS[@]}"
fi

if [[ ! -f "$OUT/s27_rerun_metrics.json" ]]; then
  "$PY" -m scripts.s27_rerun \
    --questions "$Q" \
    --natural-raw "$N" \
    --detect-dir "$DETECT" \
    --section4-raw "$S4RAW" \
    --section4-metrics "$S4M" \
    --section2-metrics "$S2M" \
    --detections "$SELECT/selected_detections_private.jsonl" \
    --selection "$SELECT/s27_selection.json" \
    --y-selection /data/yuli/runs/s26/d16/y_selection.json \
    --headset "$AUTO/headset_selection.json" \
    --model "$MODEL" \
    --out "$OUT" \
    "${STOP_ARGS[@]}"
fi
