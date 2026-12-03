#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
ITEMS=/data/yuli/runs/s31/newdata-sealed-v1/s31_items-v1.jsonl
S4M=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-s34-r1/s16_section4_metrics.json
S2M=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-r5/s16_section2_metrics.json
GRID=/data/yuli/runs/s30/dev-v2/s30_cicm_grid_metrics.json
HEADS=/data/yuli/runs/s29/dev/cicm_head_selection.json
FREEZE=/data/yuli/runs/s31/freeze/method-freeze-v2.json
OUT=/data/yuli/runs/s31/final

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

if [[ ! -f "$OUT/s30_detection_metrics.json" ]]; then
  "$PY" -m scripts.s30_detection \
    --items "$ITEMS" \
    --section4-metrics "$S4M" \
    --section2-metrics "$S2M" \
    --model "$MODEL" \
    --out "$OUT" \
    --threshold -2.0 \
    --expected-items 446
fi

if [[ ! -f "$OUT/s31_final_metrics.json" ]]; then
  "$PY" -m scripts.s31_final \
    --items "$ITEMS" \
    --expected-items 446 \
    --detections "$OUT/detections_private.jsonl" \
    --freeze "$FREEZE" \
    --cicm-grid "$GRID" \
    --head-selection "$HEADS" \
    --model "$MODEL" \
    --out "$OUT"
fi
