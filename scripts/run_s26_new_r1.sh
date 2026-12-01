#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
OUT=/data/yuli/runs/s26/new-r1

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

if [[ ! -f "$OUT/s26_new_run_metrics.json" ]]; then
  "$PY" -m scripts.s26_new_run \
    --data /data/yuli/runs/s26/newdata/s26_newdata_r1.jsonl \
    --model "$MODEL" \
    --y-selection /data/yuli/runs/s26/d16/y_selection.json \
    --out "$OUT"
fi
