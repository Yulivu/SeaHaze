#!/usr/bin/env bash
# CPU analysis is gated on completion of all three 27B sources.
set -euo pipefail
P=/data/yuli/projects/ACL_SeaHaze
CODE=/data/yuli/code/ACL_SeaHaze
GPU=GPU-95f7bed8-be93-501d-b266-59504ed186d8
LOG="$P/logs/s10_p27b_analysis_after_27b.log"
OUT="$P/runs/s10/analysis/p27b_r1.json"
pid=$(<"$P/logs/s10_27b_r1.pid")
[[ "$pid" =~ ^[0-9]+$ ]] || { echo 'invalid 27B PID' >&2; exit 1; }
printf '[p27b-analysis] waiter_pid=%s wait_pid=%s gpu=%s log=%s output=%s commit=%s\n' \
  "$$" "$pid" "$GPU" "$LOG" "$OUT" "$(git -C "$CODE" rev-parse HEAD)"
while kill -0 "$pid" 2>/dev/null; do sleep 60; done
[[ $(grep -Fxc '[s10] finished' "$P/logs/s10_27b_r1.log") -eq 3 ]] || {
  echo '27B queue incomplete; inspect and resume its original launcher' >&2; exit 1;
}
[[ ! -e "$OUT" ]] || { echo 'analysis already exists; preserve it' >&2; exit 1; }
source "$CODE/scripts/b300_env.sh"
export PYTHONPATH="$CODE/src"
cd "$CODE"
python scripts/s10_analyze_p27b.py --rules "$P/runs/s10/p-27b-r1/rules.jsonl" \
  --oracle "$P/runs/s10/p-27b-r1/lme_oracle.jsonl" \
  --distractor "$P/runs/s10/p-27b-r1/lme_distractor.jsonl" \
  --expected-questions "$P/data/processed/p0b_questions.jsonl" --out "$OUT" &
child=$!
printf '[p27b-analysis] cpu_pid=%s gpu=%s log=%s output=%s commit=%s\n' \
  "$child" "$GPU" "$LOG" "$OUT" "$(git rev-parse HEAD)"
wait "$child"
printf '[p27b-analysis] finished output=%s\n' "$OUT"
