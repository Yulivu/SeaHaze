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
KU_BUILD="$PROJECT/runs/s10/t-ledger-ku-build-r1"
KU_DETECTOR="$PROJECT/runs/s10/u-ku-r1/detector_lme_oracle.jsonl"
KU_LAST8_DETECTOR="$KU_BUILD/detector_lme_oracle_last8.jsonl"
KU_FULL_OUT="$PROJECT/runs/s10/t-ledger-ku-full-r1"
KU_LAST8_OUT="$PROJECT/runs/s10/t-ledger-ku-last8-r1"
SUMMARY_RULES="$PROJECT/runs/s10/t-summary-rules-build-r1"
SUMMARY_KU="$PROJECT/runs/s10/t-summary-ku-build-r1"
GPU=GPU-95f7bed8-be93-501d-b266-59504ed186d8

[[ "$CUDA_VISIBLE_DEVICES" == "$GPU" ]] || { echo 'unexpected GPU selection' >&2; exit 1; }
[[ -f "$PROJECT/runs/s10/t-natural-r1/rules.jsonl" ]] || { echo 'T natural output missing' >&2; exit 1; }
[[ $(wc -l < "$PROJECT/runs/s10/t-natural-r1/rules.jsonl") -eq 60 ]] || {
  echo 'T natural incomplete; inspect and resume before ledger' >&2; exit 1;
}
grep -Fqx '[s10] finished' "$PROJECT/logs/s10_t_natural_after_27b.log" || {
  echo 'T natural completion marker missing; inspect before ledger' >&2; exit 1;
}

run_step() {
  local name="$1" out="$2" child
  shift 2
  local free_mib anon
  free_mib=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  anon=$(awk '$1 == "anon" {print $2}' /sys/fs/cgroup/memory.stat)
  [[ "$free_mib" =~ ^[0-9]+$ && "$free_mib" -ge 40960 ]] || { echo 'GPU1 memory headroom' >&2; exit 1; }
  [[ "$anon" =~ ^[0-9]+$ && "$anon" -lt 200000000000 ]] || { echo 'cgroup anon limit' >&2; exit 1; }
  "$@" & child=$!
  printf '[t-ledger] step=%s pid=%s gpu=%s log=%s output=%s commit=%s\n' \
    "$name" "$child" "$CUDA_VISIBLE_DEVICES" "$PROJECT/logs/s10_t_ledger_after_natural.log" \
    "$out" "$(git -C "$CODE_ROOT" rev-parse HEAD)"
  wait "$child"
}

if [[ -e "$LAST8_OUT/rules.jsonl" && ! -e "$LAST8_DETECTOR" ]]; then
  echo 'Existing last-eight output predates detector mapping; preserve it and use a new output directory.' >&2
  exit 1
fi
if [[ -e "$KU_LAST8_OUT/lme_oracle.jsonl" && ! -e "$KU_LAST8_DETECTOR" ]]; then
  echo 'Existing knowledge last-eight output predates detector mapping; preserve it.' >&2
  exit 1
fi

run_step rules-build "$BUILD" python scripts/s10_build_t_ledger.py \
  --model "$MODEL" \
  --questions "$PROJECT/data/processed/s10_p_rules_questions.jsonl" \
  --out-dir "$BUILD"

run_step rules-map "$LAST8_DETECTOR" python scripts/s10_map_last8_detector.py \
  --full "$BUILD/ledger_full_questions.jsonl" \
  --last8 "$BUILD/ledger_last8_questions.jsonl" \
  --detector "$DETECTOR" --out "$LAST8_DETECTOR"

run_step rules-full "$PROJECT/runs/s10/t-ledger-full-r1" python scripts/s10_run.py \
  --model "$MODEL" \
  --skip-detector \
  --detector-file "$DETECTOR" \
  --questions "$BUILD/ledger_full_questions.jsonl" \
  --source rules \
  --no-recall \
  --out "$PROJECT/runs/s10/t-ledger-full-r1"

run_step rules-last8 "$LAST8_OUT" python scripts/s10_run.py \
  --model "$MODEL" \
  --skip-detector \
  --detector-file "$LAST8_DETECTOR" \
  --questions "$BUILD/ledger_last8_questions.jsonl" \
  --source rules \
  --no-recall \
  --out "$LAST8_OUT"

run_step oracle-build "$KU_BUILD" python scripts/s10_build_t_ledger.py \
  --model "$MODEL" --questions "$PROJECT/data/processed/p0b_questions.jsonl" \
  --source knowledge_update_oracle \
  --stage-a-summary "$PROJECT/runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json" \
  --out-dir "$KU_BUILD"

run_step oracle-map "$KU_LAST8_DETECTOR" python scripts/s10_map_last8_detector.py \
  --full "$KU_BUILD/ledger_full_questions.jsonl" --last8 "$KU_BUILD/ledger_last8_questions.jsonl" \
  --detector "$KU_DETECTOR" --out "$KU_LAST8_DETECTOR"

run_step oracle-full "$KU_FULL_OUT" python scripts/s10_run.py --model "$MODEL" --skip-detector --detector-file "$KU_DETECTOR" \
  --questions "$KU_BUILD/ledger_full_questions.jsonl" --source lme_oracle --no-recall --out "$KU_FULL_OUT"

run_step oracle-last8 "$KU_LAST8_OUT" python scripts/s10_run.py --model "$MODEL" --skip-detector --detector-file "$KU_LAST8_DETECTOR" \
  --questions "$KU_BUILD/ledger_last8_questions.jsonl" --source lme_oracle --no-recall --out "$KU_LAST8_OUT"

run_step summary-rules-build "$SUMMARY_RULES" python scripts/s10_build_t_summary.py \
  --model "$MODEL" --questions "$PROJECT/data/processed/s10_p_rules_questions.jsonl" \
  --source ritual_rules --out-dir "$SUMMARY_RULES"

run_step summary-rules-score "$PROJECT/runs/s10/t-summary-rules-r1" python scripts/s10_run.py \
  --model "$MODEL" --skip-detector --detector-file "$LAST8_DETECTOR" \
  --questions "$SUMMARY_RULES/summary_questions.jsonl" --source rules --no-controls --no-recall \
  --out "$PROJECT/runs/s10/t-summary-rules-r1"

run_step summary-oracle-build "$SUMMARY_KU" python scripts/s10_build_t_summary.py \
  --model "$MODEL" --questions "$PROJECT/data/processed/p0b_questions.jsonl" \
  --source knowledge_update_oracle \
  --stage-a-summary "$PROJECT/runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json" \
  --out-dir "$SUMMARY_KU"

run_step summary-oracle-score "$PROJECT/runs/s10/t-summary-ku-r1" python scripts/s10_run.py \
  --model "$MODEL" --skip-detector --detector-file "$KU_LAST8_DETECTOR" \
  --questions "$SUMMARY_KU/summary_questions.jsonl" --source lme_oracle --no-controls --no-recall \
  --out "$PROJECT/runs/s10/t-summary-ku-r1"
