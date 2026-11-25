#!/usr/bin/env bash
# Analyze the remaining T controls only after the ledger queue has ended.
set -euo pipefail
P=/data/yuli/projects/ACL_SeaHaze
CODE=/data/yuli/code/ACL_SeaHaze
GPU=GPU-95f7bed8-be93-501d-b266-59504ed186d8
LOG="$P/logs/s10_t_extra_analysis_after_ledger.log"
OUT="$P/runs/s10/analysis/t_memory_extra_r1.json"
pid=$(<"$P/logs/s10_t_ledger_after_natural.pid")
[[ "$pid" =~ ^[0-9]+$ ]] || { echo 'invalid T ledger PID' >&2; exit 1; }
printf '[t-extra] waiter_pid=%s wait_pid=%s gpu=%s log=%s output=%s commit=%s\n' \
  "$$" "$pid" "$GPU" "$LOG" "$OUT" "$(git -C "$CODE" rev-parse HEAD)"
while kill -0 "$pid" 2>/dev/null; do sleep 60; done
grep -Fqx '[summary] finished source=ritual_rules questions=60' "$P/logs/s10_t_ledger_after_natural.log" || {
  echo 'rule summary build incomplete' >&2; exit 1;
}
grep -Fqx '[summary] finished source=knowledge_update_oracle questions=31' "$P/logs/s10_t_ledger_after_natural.log" || {
  echo 'oracle summary build incomplete' >&2; exit 1;
}
[[ ! -e "$OUT" ]] || { echo 'analysis already exists; preserve it' >&2; exit 1; }
source "$CODE/scripts/b300_env.sh"
export PYTHONPATH="$CODE/src"
cd "$CODE"
python scripts/s10_analyze_t_extra.py \
  --rules-summary "$P/runs/s10/t-summary-rules-r1/rules.jsonl" \
  --rules-natural "$P/runs/s10/t-natural-r1/rules.jsonl" \
  --oracle-full "$P/runs/s10/t-ledger-ku-full-r1/lme_oracle.jsonl" \
  --oracle-last8 "$P/runs/s10/t-ledger-ku-last8-r1/lme_oracle.jsonl" \
  --oracle-summary "$P/runs/s10/t-summary-ku-r1/lme_oracle.jsonl" \
  --oracle-ledgers "$P/runs/s10/t-ledger-ku-build-r1/ledgers.jsonl" \
  --stage-a-summary "$P/runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json" --out "$OUT" &
child=$!
printf '[t-extra] cpu_pid=%s gpu=%s log=%s output=%s commit=%s\n' \
  "$child" "$GPU" "$LOG" "$OUT" "$(git rev-parse HEAD)"
wait "$child"
printf '[t-extra] finished output=%s\n' "$OUT"
