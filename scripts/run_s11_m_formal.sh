#!/usr/bin/env bash
# Run and gate the reduced independent M design without touching legacy queues.
set -euo pipefail
umask 077
: "${CODE_ROOT:?}" "${PROJECT_DATA:?}" "${S11_MODEL:?}" "${S11_GPU:?}" "${S11_T_PID:?}"
export PYTHONPATH="$CODE_ROOT/src:$CODE_ROOT"
cd "$CODE_ROOT"
P="$PROJECT_DATA"
QUESTIONS="$P/data/processed/s10_m_questions_v2.jsonl"
DETECTOR="$P/runs/s10/m-r2-corrected/detector_rules.jsonl"
U="$P/runs/s11/u-rules-independent-r1"
U_GATE="$P/runs/s11/u-rules-post-check-r1/gate.json"
STAGE_A="$P/runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json"
INPUT="$P/runs/s11/m-independent-k0k6-r1-questions.jsonl"
OUT="$P/runs/s11/m-independent-k0k6-r1"
GATE="$P/runs/s11/m-independent-k0k6-r1-gate.json"
[[ "$CUDA_VISIBLE_DEVICES" == "$S11_GPU" && "$S11_T_PID" =~ ^[0-9]+$ ]]
[[ "$(ps -p "$S11_T_PID" -o stat= | cut -c1)" == T ]]
[[ ! -e "$INPUT" && ! -e "$OUT" && ! -e "$GATE" ]]
[[ -d "$S11_MODEL" && -r "$DETECTOR" ]]
apps=$(nvidia-smi -i "$S11_GPU" --query-compute-apps=pid --format=csv,noheader,nounits)
free=$(nvidia-smi -i "$S11_GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
anon=$(awk '$1 == "anon" {print $2}' /sys/fs/cgroup/memory.stat)
oom=$(awk '$1 == "oom_kill" {print $2}' /sys/fs/cgroup/memory.events)
[[ -z "$apps" && "$free" =~ ^[0-9]+$ && "$free" -ge 40960 ]]
[[ "$anon" =~ ^[0-9]+$ && "$anon" -lt 200000000000 && "$oom" == 0 ]]
python scripts/s11_prepare_m.py --questions "$QUESTIONS" --detector "$DETECTOR" --out "$INPUT"
CUDA_VISIBLE_DEVICES="" python - "$U" "$U_GATE" "$STAGE_A" "$INPUT" <<'PY'
import json, sys
from pathlib import Path
from scripts.s11_m_gate import rows
from seahaze.constants import SOURCE_RULES
u, gate, summary, questions = map(Path, sys.argv[1:])
g = json.loads(gate.read_text())
assert g.get('status') == 'PASS' and g.get('bases') == 60 and g.get('effective_bases') == 55
assert g.get('fresh_checked_bases') == 5 and 0 <= g.get('fresh_max_abs', float('inf')) < 1e-2
records = rows(u / 'rules.jsonl')
assert len(records) == 60 and len({x['info']['base_id'] for x in records}) == 60
effective = set(json.loads(summary.read_text())['sources'][SOURCE_RULES]['effective_ids'])
assert len(effective) == 55
assert len(rows(questions)) == 240
print('[m-formal] U gate, stage-A set and reduced design PASS', flush=True)
PY
printf '[m-formal] wrapper_pid=%s gpu=%s commit=%s output=%s\n' \
  "$$" "$S11_GPU" "$(git rev-parse HEAD)" "$OUT"
python scripts/s10_run.py --model "$S11_MODEL" --questions "$INPUT" --source rules \
  --skip-detector --detector-file "$DETECTOR" --no-controls --no-recall --full-grid \
  --score-mode independent --selfcheck-first 5 --out "$OUT" &
child=$!
printf '[m-formal] worker_pid=%s\n' "$child"
wait "$child"
CUDA_VISIBLE_DEVICES="" python -m scripts.s11_m_gate --run "$OUT" --u-run "$U" --u-gate "$U_GATE" \
  --questions "$QUESTIONS" --stage-a-summary "$STAGE_A" --out "$GATE"
printf '[m-formal] archive and self-check 5 gate PASS\n'
