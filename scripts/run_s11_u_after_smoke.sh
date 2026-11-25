#!/usr/bin/env bash
# Continue only after the independent-scoring smoke and real GPU diagnostic pass.
set -euo pipefail
umask 077
source /data/yuli/code/ACL_SeaHaze/scripts/b300_env.sh
export PYTHONPATH="$CODE_ROOT/src:$CODE_ROOT"
cd "$CODE_ROOT"
P="$PROJECT_DATA"
GPU=GPU-95f7bed8-be93-501d-b266-59504ed186d8
SMOKE_PID_FILE="$P/logs/s11_independent_smoke_r1.pid"
SMOKE_LOG="$P/logs/s11_independent_smoke_r1.log"
SMOKE="$P/runs/s11/independent-smoke-r1"
VERIFY="$P/runs/s11/independent-verify-r1"
OUT="$P/runs/s11/u-rules-independent-r1"
MODEL=/data/yuli/models/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218
[[ "$CUDA_VISIBLE_DEVICES" == "$GPU" ]]
[[ ! -e "$OUT" ]] || { echo '[s11-u] output exists; preserve and inspect' >&2; exit 1; }
pid=$(<"$SMOKE_PID_FILE")
[[ "$pid" =~ ^[0-9]+$ ]]
printf '[s11-u] waiter_pid=%s smoke_pid=%s gpu=%s commit=%s\n' "$$" "$pid" "$GPU" "$(git rev-parse HEAD)"
while kill -0 "$pid" 2>/dev/null; do
  stat=$(ps -p "$pid" -o stat= | awk '{print $1}')
  [[ "$stat" == Z* ]] && break
  sleep 30
done
grep -Fqx '[s10] finished' "$SMOKE_LOG" || { echo '[s11-u] smoke did not finish' >&2; exit 1; }
grep -Fqx '[s11-smoke] finished' "$SMOKE_LOG" || { echo '[s11-u] smoke wrapper failed' >&2; exit 1; }
python scripts/s11_smoke_gate.py --smoke-dir "$SMOKE" --verify-dir "$VERIFY"
[[ "$(ps -p 256774 -o stat= | cut -c1)" == T ]] || {
  echo '[s11-u] original T coordinator no longer paused; inspect first' >&2; exit 1;
}
[[ ! -e "$OUT" ]] || { echo '[s11-u] output appeared; inspect, do not duplicate' >&2; exit 1; }
apps=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader,nounits)
free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
anon=$(awk '$1 == "anon" {print $2}' /sys/fs/cgroup/memory.stat)
[[ -z "$apps" && "$free" =~ ^[0-9]+$ && "$free" -ge 40960 ]] || {
  echo '[s11-u] GPU1 busy or insufficient headroom; inspect before retry' >&2; exit 1;
}
[[ "$anon" =~ ^[0-9]+$ && "$anon" -lt 200000000000 ]] || {
  echo '[s11-u] cgroup anonymous memory guard' >&2; exit 1;
}
python scripts/s10_run.py --model "$MODEL" --questions "$P/data/processed/p0b_questions.jsonl" \
  --source rules --skip-detector --detector-file "$P/runs/s10/u-r1/detector_rules.jsonl" \
  --score-mode independent --selfcheck-first 5 --out "$OUT" &
child=$!
printf '[s11-u] worker_pid=%s gpu=%s output=%s commit=%s\n' "$child" "$GPU" "$OUT" "$(git rev-parse HEAD)"
wait "$child"
printf '[s11-u] scoring finished; independent post-run checks still required\n'
