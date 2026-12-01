#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.5-27b/81a287ca484a5e71148f5beb7f367bb5286d70f9
Q=/data/yuli/projects/ACL_SeaHaze/runs/s12/supp14-20261127-r1/t3_questions.jsonl
OUT=/data/yuli/runs/s26/newdata

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

if [[ ! -f "$OUT/s26_newdata_manifest.json" ]]; then
  "$PY" -m scripts.s26_newdata --questions "$Q" --model "$MODEL" --out "$OUT"
fi
