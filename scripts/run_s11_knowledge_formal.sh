#!/usr/bin/env bash
# Independent knowledge runs; gate each before proceeding or publishing U2.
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
RULES="$P/runs/s11/u-rules-independent-r1/rules.jsonl"
ANALYSIS="$P/runs/s11/u-knowledge-equal-fold-r1"
[[ "$CUDA_VISIBLE_DEVICES" == "$GPU" ]]
[[ ! -e "$ANALYSIS" ]] || { echo '[knowledge-formal] analysis exists' >&2; exit 1; }
python - "$P" <<'PY'
import json, sys
from pathlib import Path
from scripts.s10_run import stage_a_effective_questions
from seahaze.persistence import read_questions
from seahaze.s10 import SOURCE_ALIASES
p = Path(sys.argv[1])
gate = json.loads((p / 'runs/s11/u-rules-post-check-r1/gate.json').read_text())
rules = json.loads((p / 'runs/s11/u-rules-equal-fold-r1/u_rules.json').read_text())
assert gate['status'] == 'PASS' and gate['bases'] == 60 and gate['effective_bases'] == 55
assert rules['U1']['pass'] is False and rules['U2']['status'] == 'NOT_RUN'
summary = json.loads((p / 'runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json').read_text())
questions = read_questions(p / 'data/processed/p0b_questions.jsonl')
for source, count in (('lme_oracle', 31), ('lme_distractor', 30)):
    x = json.loads((p / f'runs/s11/knowledge-smoke-{source}-gate-r1.json').read_text())
    assert x['status'] == 'PASS' and x['source'] == source and x['bases'] == 1
    assert x['fresh_checked_bases'] == 1 and x['fresh_max_abs'] < 1e-2
    assert not (p / f'runs/s11/knowledge-{source}-independent-r1').exists()
    assert not (p / f'runs/s11/knowledge-{source}-gate-r1.json').exists()
    eligible = [q for q in questions if q.source == SOURCE_ALIASES[source]]
    expected = {q.question_id for q in stage_a_effective_questions(eligible, SOURCE_ALIASES[source], summary)}
    records = [json.loads(line) for line in (p / f'runs/s10/u-ku-r1/detector_{source}.jsonl').read_text().splitlines() if line.strip()]
    detected = [row['base_id'] for row in records]
    assert len(expected) == count and len(detected) == len(set(detected)) and expected <= set(detected)
PY
for source in lme_oracle lme_distractor; do
  OUT="$P/runs/s11/knowledge-${source}-independent-r1"
  GATE="$P/runs/s11/knowledge-${source}-gate-r1.json"
  DET="$P/runs/s10/u-ku-r1/detector_${source}.jsonl"
  [[ "$(ps -p 256774 -o stat= | cut -c1)" == T ]] || { echo '[knowledge-formal] T coordinator not stopped' >&2; exit 1; }
  [[ ! -e "$OUT" && ! -e "$GATE" && -r "$DET" ]] || { echo '[knowledge-formal] destination or detector preflight failed' >&2; exit 1; }
  apps=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader,nounits)
  free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  anon=$(awk '$1 == "anon" {print $2}' /sys/fs/cgroup/memory.stat)
  oom=$(awk '$1 == "oom_kill" {print $2}' /sys/fs/cgroup/memory.events)
  [[ -z "$apps" && "$free" =~ ^[0-9]+$ && "$free" -ge 40960 && "$anon" =~ ^[0-9]+$ && "$anon" -lt 200000000000 && "$oom" == 0 ]] || {
    echo '[knowledge-formal] GPU or cgroup guard failed' >&2; exit 1;
  }
  printf '[knowledge-formal] source=%s gpu=%s commit=%s output=%s\n' "$source" "$GPU" "$(git rev-parse HEAD)" "$OUT"
  python scripts/s10_run.py --model "$MODEL" --questions "$QUESTIONS" --stage-a-summary "$STAGE_A" \
    --source "$source" --skip-detector --detector-file "$DET" --score-mode independent \
    --selfcheck-first 5 --out "$OUT" &
  child=$!
  printf '[knowledge-formal] source=%s worker_pid=%s\n' "$source" "$child"
  wait "$child"
  python -m scripts.s11_knowledge_gate --run "$OUT" --source "$source" --questions "$QUESTIONS" \
    --stage-a-summary "$STAGE_A" --out "$GATE"
done
[[ ! -e "$ANALYSIS" ]] || { echo '[knowledge-formal] analysis appeared' >&2; exit 1; }
mkdir -m 700 "$ANALYSIS"
CUDA_VISIBLE_DEVICES="" python scripts/s10_analyze_u.py --rules "$RULES" --stage-a-summary "$STAGE_A" \
  --variant-mode paraphrase --ku "$P/runs/s11/knowledge-lme_oracle-independent-r1/lme_oracle.jsonl,$P/runs/s11/knowledge-lme_distractor-independent-r1/lme_distractor.jsonl" \
  --out "$ANALYSIS/u_rules_knowledge.json"
python - "$ANALYSIS/u_rules_knowledge.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert not r['U1']['pass'] and r['U2']['status'] == 'RUN_FALLBACK_U1_FAIL'
h = r['U2']['history']
assert set(h) == {'oracle', 's_with_short_distractors'}
assert h['oracle']['full']['n_points'] == h['oracle']['method']['n_points'] == 31
assert h['s_with_short_distractors']['full']['n_points'] == h['s_with_short_distractors']['method']['n_points'] == 30
PY
printf '[knowledge-formal] complete analysis=%s/u_rules_knowledge.json\n' "$ANALYSIS"
