#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
RUN_ROOT=/data/yuli/runs/s35
MAX_USED_MIB=${S35_MAX_USED_MIB:-190000}
LOCK="$RUN_ROOT/supervisor.lock"

mkdir -p "$RUN_ROOT"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "S35 supervisor is already active"
  exit 0
fi

while true; do
  used=$(nvidia-smi --id=1 --query-gpu=memory.used \
    --format=csv,noheader,nounits | tr -d ' ')
  if [[ "$used" -le "$MAX_USED_MIB" ]]; then
    break
  fi
  printf '{"phase":"S35_wait_gpu1","memory_used_mib":%s,"limit_mib":%s}\n' \
    "$used" "$MAX_USED_MIB"
  sleep 30
done

export S35_CODE_COMMIT=${S35_CODE_COMMIT:-$(git -C "$ROOT" rev-parse HEAD)}
"$ROOT/scripts/run_s35_multi.sh"
"$ROOT/scripts/run_s35_dev2.sh"

printf '{"phase":"S35_all_complete","code_commit":"%s"}\n' \
  "$S35_CODE_COMMIT" | tee "$RUN_ROOT/S35_ALL_COMPLETE.json"
