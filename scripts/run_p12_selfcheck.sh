#!/usr/bin/env bash
# Sequential P12 model self-checks; preserve all existing outputs.
set -euo pipefail
umask 077

root=${1:?P12 run root required}
commit=${2:?committed code identifier required}
cd "$root/code_v2"
out="$root/run"
exec 9>>"$out/selfcheck_supervisor.lock"
flock -n 9 || exit 1
stage=setup
trap 'result=$?; printf "stage=%s exit=%d\n" "$stage" "$result" >>"$out/selfcheck_supervisor_exits.log"' EXIT

export CUDA_VISIBLE_DEVICES=1 RESET_ALLOW_LOCAL_MODEL=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 VLLM_NO_USAGE_STATS=1
export PYTHONPATH="$PWD:$PWD/src"
for family in qwen gemma mistral; do
  stage=$family
  case "$family" in
    qwen) parent=/data/yuli/models/qwen3.8-27b ;;
    gemma) parent=/data/yuli/models/gemma-4-31b-it ;;
    mistral) parent=/data/yuli/models/mistral-small-3.2-24b ;;
  esac
  models=()
  for path in "$parent"/*; do
    [[ -f "$path/config.json" ]] && models+=("$path")
  done
  [[ ${#models[@]} -eq 1 ]]
  model=${models[0]}
  revision=${model##*/}
  log="$out/${family}_selfcheck_0000.log"
  (set -o noclobber; exec >"$log" 2>&1
   exec /data/yuli/envs/vllm/bin/python scripts/reset_p12_unique.py judge \
     --out "$out" --model "$model" --family "$family" --phase selfcheck \
     --model-revision "$revision" --code-commit "$commit" --physical-gpu 1 --execute)
done
stage=complete
