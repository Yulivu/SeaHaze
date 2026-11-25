#!/usr/bin/env bash
# Supplement 10 section 5.1: build ledgers, then score full-history and last-8 contexts.
set -euo pipefail

source /data/yuli/code/ACL_SeaHaze/scripts/b300_env.sh
export PYTHONPATH="$CODE_ROOT/src"

MODEL=/data/yuli/models/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218
PROJECT=/data/yuli/projects/ACL_SeaHaze
BUILD="$PROJECT/runs/s10/t-ledger-build-r1"
DETECTOR="$PROJECT/runs/s10/u-r1/detector_rules.jsonl"
LAST8_DETECTOR="$BUILD/detector_rules_last8.jsonl"
LAST8_OUT="$PROJECT/runs/s10/t-ledger-last8-r1"

if [[ -e "$LAST8_OUT/rules.jsonl" && ! -e "$LAST8_DETECTOR" ]]; then
  echo 'Existing last-eight output predates detector mapping; preserve it and use a new output directory.' >&2
  exit 1
fi

python scripts/s10_build_t_ledger.py \
  --model "$MODEL" \
  --questions "$PROJECT/data/processed/s10_p_rules_questions.jsonl" \
  --out-dir "$BUILD"

python scripts/s10_map_last8_detector.py \
  --full "$BUILD/ledger_full_questions.jsonl" \
  --last8 "$BUILD/ledger_last8_questions.jsonl" \
  --detector "$DETECTOR" --out "$LAST8_DETECTOR"

python scripts/s10_run.py \
  --model "$MODEL" \
  --skip-detector \
  --detector-file "$DETECTOR" \
  --questions "$BUILD/ledger_full_questions.jsonl" \
  --source rules \
  --no-recall \
  --out "$PROJECT/runs/s10/t-ledger-full-r1"

python scripts/s10_run.py \
  --model "$MODEL" \
  --skip-detector \
  --detector-file "$LAST8_DETECTOR" \
  --questions "$BUILD/ledger_last8_questions.jsonl" \
  --source rules \
  --no-recall \
  --out "$LAST8_OUT"
