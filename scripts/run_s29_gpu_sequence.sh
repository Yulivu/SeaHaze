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
SELECTED=/data/yuli/runs/s26/s27/select/selected_detections_private.jsonl
SPANS=/data/yuli/runs/s26/s27/rerun/auto_spans.json
J1=/data/yuli/runs/s26/s27/recheck/j1_recheck_private.jsonl
S27ROWS=/data/yuli/runs/s26/s27/rerun
OUT=/data/yuli/runs/s29/dev
NEWDATA=/data/yuli/runs/s29/newdata-generation-v1

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

while [[ ! -f "$NEWDATA/.done" ]]; do
  sleep 60
done

if [[ ! -f "$OUT/s29_variance_metrics.json" || ! -f "$OUT/s29_confident_metrics.json" ]]; then
  "$PY" -m scripts.s29_local_runs \
    --questions "$Q" \
    --natural-raw "$N" \
    --detect-dir "$DETECT" \
    --section4-raw "$S4RAW" \
    --section4-metrics "$S4M" \
    --section2-metrics "$S2M" \
    --detections "$SELECTED" \
    --auto-spans "$SPANS" \
    --j1-rows "$J1" \
    --s27-rows "$S27ROWS" \
    --model "$MODEL" \
    --out "$OUT"
fi

if [[ ! -f "$OUT/s29_cicm_metrics.json" || ! -f "$OUT/s29_instaboost_metrics.json" ]]; then
  "$PY" -m scripts.s29_methods \
    --questions "$Q" \
    --natural-raw "$N" \
    --detect-dir "$DETECT" \
    --section4-raw "$S4RAW" \
    --section4-metrics "$S4M" \
    --section2-metrics "$S2M" \
    --detections "$SELECTED" \
    --auto-spans "$SPANS" \
    --model "$MODEL" \
    --out "$OUT"
fi

date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/.done"
