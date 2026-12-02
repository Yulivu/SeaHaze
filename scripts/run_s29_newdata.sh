#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
SELECT=/data/yuli/runs/s29/newdata-selection-v1
OUT=/data/yuli/runs/s29/newdata-generation-v1
SEALED=/data/yuli/runs/s29/newdata-sealed-v1
GPU_INDEX=1

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"
mkdir -p "$SEALED"

while true; do
  apps=$(nvidia-smi --id="$GPU_INDEX" --query-compute-apps=pid --format=csv,noheader,nounits || true)
  used=$(nvidia-smi --id="$GPU_INDEX" --query-gpu=memory.used --format=csv,noheader,nounits)
  util=$(nvidia-smi --id="$GPU_INDEX" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  if [[ -z "${apps//[[:space:]]/}" ]] && (( used < 1000 && util < 5 )); then
    break
  fi
  sleep 60
done

if [[ ! -f "$OUT/s29_generation_metrics-v1.json" ]]; then
  "$PY" -m scripts.s29_newdata_generate \
    --questions "$SELECT/s29_questions_base-v1.jsonl" \
    --model "$MODEL" \
    --out "$OUT"
fi

if [[ ! -f "$SEALED/s29_manifest-v1.json" ]]; then
  "$PY" -m scripts.s29_build_items \
    --questions "$SELECT/s29_questions_base-v1.jsonl" \
    --natural-rows "$OUT/s29_natural_private-v1.jsonl" \
    --hard-rows "$OUT/s29_hard_negative_private-v1.jsonl" \
    --out "$SEALED"
fi

date -u +%Y-%m-%dT%H:%M:%SZ > "$SEALED/.done"
