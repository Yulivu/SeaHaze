#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
NEW=/data/yuli/runs/s26/newdata/s26_newdata_r1.jsonl
Q=/data/yuli/projects/ACL_SeaHaze/runs/s12/supp14-20261127-r1/t3_questions.jsonl
N=/data/yuli/projects/ACL_SeaHaze/runs/s18/s18-20261127-b-r1/s18_b_natural_private.jsonl
DETECT=/data/yuli/projects/ACL_SeaHaze/runs/s20/s20-20261128-r1/detect
S4RAW=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-s34-r1/s16_section4_raw.jsonl
S4M=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-s34-r1/s16_section4_metrics.json
S2M=/data/yuli/projects/ACL_SeaHaze/runs/s16/s16-20261127-r5/s16_section2_metrics.json
OUT=${S28_OUT:-/data/yuli/runs/s28/gpu-r1}

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

SMOKE_ARGS=()
if [[ "${S28_SMOKE:-0}" == "1" ]]; then
  SMOKE_ARGS+=(--smoke-one-per-dataset)
fi

if [[ ! -f "$OUT/s28_gpu_metrics.json" ]]; then
  "$PY" -m scripts.s28_gpu \
    --new-records "$NEW" \
    --questions "$Q" \
    --natural-raw "$N" \
    --detect-dir "$DETECT" \
    --section4-raw "$S4RAW" \
    --section4-metrics "$S4M" \
    --section2-metrics "$S2M" \
    --model "$MODEL" \
    --out "$OUT" \
    "${SMOKE_ARGS[@]}"
fi
