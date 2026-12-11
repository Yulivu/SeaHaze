#!/usr/bin/env bash
# Resume the stalled P12 Mistral self-check without replacing checkpoints.
set -euo pipefail
umask 077

root=${1:?P12 run root required}
attempt=${2:?four-digit new attempt required}
[[ "$attempt" =~ ^[0-9]{4}$ ]]
cd "$root/code_v2"
out="$root/run"
exec 9>>"$out/selfcheck_supervisor.lock"
flock -n 9 || exit 1
stage=setup
trap 'result=$?; printf "stage=%s exit=%d\n" "$stage" "$result" >>"$out/mistral_recovery_exits.log"' EXIT

export CUDA_VISIBLE_DEVICES=1 RESET_ALLOW_LOCAL_MODEL=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 VLLM_NO_USAGE_STATS=1
# Avoid the stalled vLLM engine-core subprocess; generation is still local vLLM.
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTHONPATH="$PWD:$PWD/src"

models=()
for path in /data/yuli/models/mistral-small-3.2-24b/*; do
  [[ -f "$path/config.json" ]] && models+=("$path")
done
[[ ${#models[@]} -eq 1 ]]
model=${models[0]}
revision=${model##*/}
commit=$(/data/yuli/envs/vllm/bin/python - "$out/mistral/manifest_private.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    print(json.load(handle)["code_commit"])
PY
)
/data/yuli/envs/vllm/bin/python - "$out/mistral_recovery_runtime_${attempt}.json" <<'PY'
import json, os, sys
with open(sys.argv[1], "x", encoding="utf-8") as handle:
    os.chmod(handle.name, 0o600)
    json.dump({"vllm_v1_multiprocessing": False, "physical_gpu": 1,
               "reason": "stalled engine initialization; original checkpoints retained"}, handle)
    handle.write("\n")
    handle.flush()
    os.fsync(handle.fileno())
PY
stage=mistral
log="$out/mistral_selfcheck_${attempt}.log"
(set -o noclobber; exec >"$log" 2>&1
 exec /data/yuli/envs/vllm/bin/python scripts/reset_p12_unique.py judge \
   --out "$out" --model "$model" --family mistral --phase selfcheck \
   --model-revision "$revision" --code-commit "$commit" --physical-gpu 1 --execute)
stage=complete
