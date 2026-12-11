#!/usr/bin/env bash
# Resume the reviewed P12 self-check into the complete three-family audit.
set -euo pipefail
umask 077

root=${1:?P12 run root required}
attempt=${2:?four-digit new attempt required}
[[ "$attempt" =~ ^[0-9]{4}$ ]]
cd "$root/code_v2"
out="$root/run"
# Share the self-check lock, so a still-active self-check cannot be duplicated.
exec 9>>"$out/selfcheck_supervisor.lock"
flock -n 9 || exit 1
stage=setup
trap 'result=$?; printf "stage=%s exit=%d\n" "$stage" "$result" >>"$out/full_supervisor_exits.log"' EXIT

export CUDA_VISIBLE_DEVICES=1 RESET_ALLOW_LOCAL_MODEL=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 VLLM_NO_USAGE_STATS=1
export PYTHONPATH="$PWD:$PWD/src"
/data/yuli/envs/vllm/bin/python - "$out" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
audit = json.loads((root / "selfcheck_audit.json").read_text())
if audit.get("complete") is not True or audit.get("reviewed") is not True:
    raise SystemExit("P12 self-check review is incomplete")
PY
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
  commit=$(/data/yuli/envs/vllm/bin/python - "$out/$family/manifest_private.json" <<'PY'
import json, sys
with open(sys.argv[1]) as handle:
    print(json.load(handle)["code_commit"])
PY
  )
  log="$out/${family}_full_${attempt}.log"
  (set -o noclobber; exec >"$log" 2>&1
   exec /data/yuli/envs/vllm/bin/python scripts/reset_p12_unique.py judge \
     --out "$out" --model "$model" --family "$family" --phase all \
     --model-revision "$revision" --code-commit "$commit" --physical-gpu 1 --execute)
done
stage=complete
