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
OUT=/data/yuli/runs/s26/auto38

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

if [[ ! -f "$OUT/detect/s26_detection_metrics.json" ]]; then
  "$PY" -m scripts.s26_detect38 \
    --questions "$Q" --natural-raw "$N" --detect-dir "$DETECT" \
    --section4-raw "$S4RAW" --section4-metrics "$S4M" \
    --section2-metrics "$S2M" --model "$MODEL" --out "$OUT/detect"
fi
if [[ ! -f "$OUT/generate/s26_auto38_metrics.json" ]]; then
  "$PY" -m scripts.s26_auto38 \
    --questions "$Q" --natural-raw "$N" --detect-dir "$DETECT" \
    --section4-raw "$S4RAW" --section4-metrics "$S4M" \
    --section2-metrics "$S2M" \
    --detections "$OUT/detect/chain_filtered_detections_private.jsonl" \
    --y-selection /data/yuli/runs/s26/d16/y_selection.json \
    --model "$MODEL" --out "$OUT/generate"
fi
if [[ ! -f "$OUT/report.json" ]]; then
  "$PY" -m scripts.s26_auto38_report \
    --questions "$Q" --natural-raw "$N" --detect-dir "$DETECT" \
    --section4-raw "$S4RAW" --section4-metrics "$S4M" \
    --section2-metrics "$S2M" \
    --rows "$OUT/generate/responses_private.jsonl" \
    --raw-detections "$OUT/detect/detections_private.jsonl" \
    --filtered-detections "$OUT/detect/chain_filtered_detections_private.jsonl" \
    --out "$OUT/report.json"
fi
