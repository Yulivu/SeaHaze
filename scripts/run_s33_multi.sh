#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
DATA=/data/yuli/runs/s22/s22-f-data-r1/s22_f_data.jsonl
FREEZE=/data/yuli/runs/s31/freeze/method-freeze-v3.json
OUT=/data/yuli/runs/s33/multi
CODE_COMMIT=${S33_CODE_COMMIT:-$(git -C "$ROOT" rev-parse HEAD)}

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

if [[ ! -f "$OUT/s33_multi_metrics.json" ]]; then
  "$PY" -m scripts.s33_multi \
    --data "$DATA" \
    --freeze "$FREEZE" \
    --model "$MODEL" \
    --out "$OUT" \
    --code-commit "$CODE_COMMIT"
fi
