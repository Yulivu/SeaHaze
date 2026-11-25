#!/usr/bin/env bash
# Supplement 10 section 5.2: role-natural updates on all 60 rule questions.
set -euo pipefail

source /data/yuli/code/ACL_SeaHaze/scripts/b300_env.sh
export PYTHONPATH="$CODE_ROOT/src"

MODEL=/data/yuli/models/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218
PROJECT=/data/yuli/projects/ACL_SeaHaze
OUT="$PROJECT/runs/s10/t-natural-r1"

python scripts/s10_run.py \
  --model "$MODEL" \
  --questions "$PROJECT/data/processed/s10_t_natural_questions.jsonl" \
  --source rules \
  --no-recall \
  --out "$OUT"
