#!/usr/bin/env bash
# The original run is preserved; execute corrected M only after its clean completion.
set -euo pipefail

source /data/yuli/code/ACL_SeaHaze/scripts/b300_env.sh
export PYTHONPATH="$CODE_ROOT/src"
cd "$CODE_ROOT"
P="$PROJECT_DATA"
ORIGINAL_PID_FILE="$P/logs/s10_m_r1.pid"
ORIGINAL_LOG="$P/logs/s10_m_r1.log"
ORIGINAL_OUTPUT="$P/runs/s10/m-r1/rules.jsonl"
QUESTIONS="$P/data/processed/s10_m_questions_v2.jsonl"
OUT="$P/runs/s10/m-r2-corrected"
MODEL=/data/yuli/models/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218
GPU=GPU-95f7bed8-be93-501d-b266-59504ed186d8

pid=$(<"$ORIGINAL_PID_FILE")
[[ "$pid" =~ ^[0-9]+$ ]] || { echo 'invalid original PID' >&2; exit 1; }
printf '[m-v2] waiter_pid=%s original_pid=%s gpu=%s commit=%s input=%s output=%s\n' \
  "$$" "$pid" "$GPU" "$(git rev-parse HEAD)" "$QUESTIONS" "$OUT"
while kill -0 "$pid" 2>/dev/null; do sleep 30; done
[[ -f "$ORIGINAL_OUTPUT" && $(wc -l < "$ORIGINAL_OUTPUT") -eq 360 ]] || {
  echo 'original M incomplete; inspect and resume its original launcher first' >&2; exit 1;
}
grep -Fqx '[s10] finished' "$ORIGINAL_LOG" || { echo 'original M did not finish cleanly' >&2; exit 1; }
[[ $(wc -l < "$QUESTIONS") -eq 360 ]] || { echo 'corrected M question count mismatch' >&2; exit 1; }
[[ "$CUDA_VISIBLE_DEVICES" == "$GPU" ]] || { echo 'unexpected GPU selection' >&2; exit 1; }
free_mib=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
[[ "$free_mib" =~ ^[0-9]+$ && "$free_mib" -ge 40960 ]] || {
  echo 'GPU1 does not have 40 GiB free' >&2; exit 1;
}
anon=$(awk '$1 == "anon" {print $2}' /sys/fs/cgroup/memory.stat)
[[ "$anon" =~ ^[0-9]+$ && "$anon" -lt 200000000000 ]] || { echo 'anon memory limit' >&2; exit 1; }
printf '[m-v2] start pid=%s gpu=%s free_mib=%s anon=%s commit=%s\n' \
  "$$" "$GPU" "$free_mib" "$anon" "$(git rev-parse HEAD)"
exec python scripts/s10_run.py --model "$MODEL" --questions "$QUESTIONS" \
  --source rules --no-recall --out "$OUT"
