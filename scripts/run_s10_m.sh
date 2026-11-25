#!/usr/bin/env bash
# Supplement 10 stage M: Qwen3-8B on the 360 constructed interference questions.
set -euo pipefail

source /data/yuli/code/ACL_SeaHaze/scripts/b300_env.sh
export PYTHONPATH="$CODE_ROOT/src"

MODEL=/data/yuli/models/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218
PROJECT=/data/yuli/projects/ACL_SeaHaze
OUT="$PROJECT/runs/s10/m-r1"

python scripts/s10_run.py \
  --model "$MODEL" \
  --questions "$PROJECT/data/processed/s10_m_questions.jsonl" \
  --source rules \
  --no-recall \
  --out "$OUT"
