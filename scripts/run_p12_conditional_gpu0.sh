#!/usr/bin/env bash
# One P12 supervisor: first two judges independently, then split cases only.
set -uo pipefail

: "${P12_OUT:?}" "${P12_CODE_COMMIT:?}" "${QWEN_MODEL:?}" "${GEMMA_MODEL:?}" "${LLAMA_MODEL:?}" "${PYTHON:?}"
if [[ ${CUDA_VISIBLE_DEVICES:-} != 0 || ${RESET_ALLOW_LOCAL_MODEL:-} != 1 ]]; then
  exit 2
fi
exec 9>>"$P12_OUT/supervisor.lock"
if ! flock -n 9; then
  exit 3
fi

run_judge() {
  local family=$1 model=$2 utilization=$3
  "$PYTHON" scripts/reset_p12_conditional.py judge \
    --out "$P12_OUT" --family "$family" --model "$model" --model-revision "${model##*/}" \
    --code-commit "$P12_CODE_COMMIT" --physical-gpu 0 --max-model-len 4096 --batch-items 16 \
    --gpu-memory-utilization "$utilization" --execute
  local result=$?
  printf '{"phase":"judge_exit","family":"%s","exit":%d}\n' "$family" "$result"
  return "$result"
}

qwen_rc=0
gemma_rc=0
run_judge qwen "$QWEN_MODEL" 0.38 || qwen_rc=$?
run_judge gemma "$GEMMA_MODEL" 0.38 || gemma_rc=$?
if (( qwen_rc != 0 || gemma_rc != 0 )); then
  exit 4
fi
run_judge llama "$LLAMA_MODEL" 0.23
