#!/usr/bin/env bash
# Two independent, one-base GPU smokes; no formal run is started here.
set -euo pipefail
umask 077
source /data/yuli/code/ACL_SeaHaze/scripts/b300_env.sh
export PYTHONPATH="$CODE_ROOT/src:$CODE_ROOT"
cd "$CODE_ROOT"
P="$PROJECT_DATA"
GPU=GPU-95f7bed8-be93-501d-b266-59504ed186d8
MODEL=/data/yuli/models/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218
QUESTIONS="$P/data/processed/p0b_questions.jsonl"
STAGE_A="$P/runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json"
[[ "$CUDA_VISIBLE_DEVICES" == "$GPU" ]]
python -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["status"]=="PASS" and x["bases"]==60 and x["effective_bases"]==55' \
  "$P/runs/s11/u-rules-post-check-r1/gate.json"
[[ "$(ps -p 256774 -o stat= | cut -c1)" == T ]] || { echo '[knowledge-smoke] T coordinator not stopped' >&2; exit 1; }
for source in lme_oracle lme_distractor; do
  OUT="$P/runs/s11/knowledge-smoke-${source}-r1"
  GATE="$P/runs/s11/knowledge-smoke-${source}-gate-r1.json"
  DET="$P/runs/s10/u-ku-r1/detector_${source}.jsonl"
  [[ ! -e "$OUT" && ! -e "$GATE" && -r "$DET" ]] || { echo '[knowledge-smoke] destination or detector preflight failed' >&2; exit 1; }
  apps=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader,nounits)
  free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  anon=$(awk '$1 == "anon" {print $2}' /sys/fs/cgroup/memory.stat)
  oom=$(awk '$1 == "oom_kill" {print $2}' /sys/fs/cgroup/memory.events)
  [[ -z "$apps" && "$free" =~ ^[0-9]+$ && "$free" -ge 40960 && "$anon" =~ ^[0-9]+$ && "$anon" -lt 200000000000 && "$oom" == 0 ]] || {
    echo '[knowledge-smoke] GPU or cgroup guard failed' >&2; exit 1;
  }
  printf '[knowledge-smoke] source=%s gpu=%s commit=%s output=%s\n' "$source" "$GPU" "$(git rev-parse HEAD)" "$OUT"
  python scripts/s10_run.py --model "$MODEL" --questions "$QUESTIONS" --stage-a-summary "$STAGE_A" \
    --source "$source" --skip-detector --detector-file "$DET" --score-mode independent \
    --selfcheck-first 5 --limit 1 --out "$OUT"
  python -m scripts.s11_knowledge_gate --run "$OUT" --source "$source" --questions "$QUESTIONS" \
    --stage-a-summary "$STAGE_A" --limit 1 --out "$GATE"
done
printf '[knowledge-smoke] both sources passed; no formal run started\n'
