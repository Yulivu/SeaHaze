#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
Q=/data/yuli/projects/ACL_SeaHaze/runs/s12/supp14-20261127-r1/t3_questions.jsonl
N=/data/yuli/projects/ACL_SeaHaze/runs/s18/s18-20261127-b-r1/s18_b_natural_private.jsonl
DETECT=/data/yuli/projects/ACL_SeaHaze/runs/s20/s20-20261128-r1/detect
S4RAW=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-s34-r1/s16_section4_raw.jsonl
S4M=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-s34-r1/s16_section4_metrics.json
S2M=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-r5/s16_section2_metrics.json
AUTO=/data/yuli/runs/s26/auto38/detect
RECHECK=/data/yuli/runs/s26/s27/recheck
OUT=/data/yuli/runs/s26/s27/select

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

if [[ ! -f "$OUT/s27_selection.json" ]]; then
  "$PY" -m scripts.s27_select \
    --questions "$Q" \
    --natural-raw "$N" \
    --detect-dir "$DETECT" \
    --section4-raw "$S4RAW" \
    --section4-metrics "$S4M" \
    --section2-metrics "$S2M" \
    --profiles "$AUTO/profiles" \
    --headset "$AUTO/headset_selection.json" \
    --old-decisions "$AUTO/j1_decisions_private.json" \
    --recheck "$RECHECK/j1_recheck_private.jsonl" \
    --generated "$RECHECK/generated_responses_private.jsonl" \
    --out "$OUT"
fi
