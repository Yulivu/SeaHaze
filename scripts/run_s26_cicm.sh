#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
DATA=/data/yuli/data/cicm/3e91e5073e9d19008d17dfd13cf0bc2d81ce811c/cicm_natural_factorial_otherdist_l0.jsonl
OUT=/data/yuli/runs/s26/cicm

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

if [[ ! -f "$OUT/s26_cicm_metrics.json" ]]; then
  "$PY" -m scripts.s26_cicm \
    --data "$DATA" \
    --model "$MODEL" \
    --revision 3e91e5073e9d19008d17dfd13cf0bc2d81ce811c \
    --out "$OUT"
fi
