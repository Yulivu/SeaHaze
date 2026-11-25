#!/usr/bin/env bash
# Supplement 10 stage P: Qwen3.8-27B (rules + knowledge update).
# Run only on an otherwise free GPU1.
set -euo pipefail

source /data/yuli/code/ACL_SeaHaze/scripts/b300_env.sh
source /data/yuli/envs/vllm/bin/activate
export PYTHONPATH="$CODE_ROOT/src"

M=/data/models/Qwen/Qwen3.8-27B
P=/data/yuli/projects/ACL_SeaHaze
MODE="${1:-full}"

case "$MODE" in
  smoke)
    OUT="$P/runs/s10/p-27b-smoke"
    RULES_LIMIT=(--limit 1)
    ;;
  full)
    OUT="$P/runs/s10/p-27b-r1"
    RULES_LIMIT=()
    ;;
  *)
    echo "usage: $0 [smoke|full]" >&2
    exit 2
    ;;
esac

mkdir -p "$OUT"

python scripts/s10_run.py \
  --model "$M" \
  --skip-detector \
  --detector-file "$P/runs/s10/u-r1/detector_rules.jsonl" \
  --questions "$P/data/processed/s10_p_rules_questions.jsonl" \
  --source rules --no-recall --no-crop --out "$OUT" "${RULES_LIMIT[@]}"

if [[ "$MODE" == "smoke" ]]; then
  exit 0
fi

python scripts/s10_run.py \
  --model "$M" \
  --skip-detector \
  --detector-file "$P/runs/s10/u-ku-r1/detector_lme_oracle.jsonl" \
  --questions "$P/data/processed/p0b_questions.jsonl" \
  --source lme_oracle --no-recall --no-crop --out "$OUT"

python scripts/s10_run.py \
  --model "$M" \
  --skip-detector \
  --detector-file "$P/runs/s10/u-ku-r1/detector_lme_distractor.jsonl" \
  --questions "$P/data/processed/p0b_questions.jsonl" \
  --source lme_distractor --no-recall --no-crop --out "$OUT"
