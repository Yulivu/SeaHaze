#!/usr/bin/env bash
# Wait for an already-running rules wrapper, then validate and analyze it on CPU.
set -euo pipefail
umask 077
if [[ $# -ne 7 ]]; then
  echo 'usage: run_s11_u_post_gate.sh CODE RUN QUESTIONS STAGE_A WRAPPER_PID RUN_LOG NEW_ANALYSIS_DIR' >&2
  exit 2
fi
CODE=$1 RUN=$2 QUESTIONS=$3 STAGE_A=$4 WRAPPER_PID=$5 RUN_LOG=$6 OUT=$7
[[ "$WRAPPER_PID" =~ ^[0-9]+$ ]] || { echo '[post-u] invalid wrapper PID' >&2; exit 1; }
[[ ! -e "$OUT" ]] || { echo '[post-u] output exists; preserve and inspect' >&2; exit 1; }
mkdir -m 700 "$OUT"
cd "$CODE"
export PYTHONPATH="$CODE/src:$CODE"
start=$(ps -p "$WRAPPER_PID" -o lstart= || true)
[[ -n "$start" ]] || { echo '[post-u] wrapper absent on entry; inspect manually' >&2; exit 1; }
printf '[post-u] waiting wrapper=%s start=%s commit=%s\n' "$WRAPPER_PID" "$start" "$(git rev-parse HEAD)"
while true; do
  current=$(ps -p "$WRAPPER_PID" -o lstart= || true)
  [[ -z "$current" ]] && break
  [[ "$current" == "$start" ]] || { echo '[post-u] wrapper PID reused; inspect' >&2; exit 1; }
  status=$(ps -p "$WRAPPER_PID" -o stat= | awk '{print $1}' || true)
  [[ -z "$status" ]] && break
  [[ "$status" == Z* ]] && break
  [[ "$status" != T* ]] || { echo '[post-u] wrapper stopped; inspect' >&2; exit 1; }
  sleep 15
done
grep -Fqx '[s10] finished' "$RUN_LOG" || { echo '[post-u] scoring completion marker missing' >&2; exit 1; }
grep -Fqx '[s11-u] scoring finished; independent post-run checks still required' "$RUN_LOG" || {
  echo '[post-u] wrapper completion marker missing' >&2; exit 1;
}
python -m scripts.s11_rules_gate --run "$RUN" --questions "$QUESTIONS" \
  --stage-a-summary "$STAGE_A" --out "$OUT/gate.json"
python scripts/s10_analyze_u.py --rules "$RUN/rules.jsonl" --stage-a-summary "$STAGE_A" \
  --variant-mode paraphrase --out "$OUT/u_rules.json"
printf '[post-u] finished gate=%s analysis=%s\n' "$OUT/gate.json" "$OUT/u_rules.json"
