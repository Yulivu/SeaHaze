#!/usr/bin/env bash
# One independent M k=0/p2 base; all paths and hardware are supplied by the caller.
set -euo pipefail
umask 077
: "${CODE_ROOT:?}" "${PROJECT_DATA:?}" "${S11_MODEL:?}" "${S11_GPU:?}" "${S11_T_PID:?}"
export PYTHONPATH="$CODE_ROOT/src:$CODE_ROOT"
cd "$CODE_ROOT"
P="$PROJECT_DATA"
U="$P/runs/s11/u-rules-independent-r1"
UG="$P/runs/s11/u-rules-post-check-r1/gate.json"
QUESTIONS="$P/data/processed/s10_m_questions_v2.jsonl"
STAGE_A="$P/runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json"
INPUT="$P/runs/s11/m-independent-smoke-r1-questions.jsonl"
OUT="$P/runs/s11/m-independent-smoke-r1"
GATE="$P/runs/s11/m-independent-smoke-r1-gate.json"
[[ "$CUDA_VISIBLE_DEVICES" == "$S11_GPU" && "$S11_T_PID" =~ ^[0-9]+$ ]]
[[ "$(ps -p "$S11_T_PID" -o stat= | cut -c1)" == T ]]
[[ ! -e "$INPUT" && ! -e "$OUT" && ! -e "$GATE" && -d "$S11_MODEL" ]]
apps=$(nvidia-smi -i "$S11_GPU" --query-compute-apps=pid --format=csv,noheader,nounits)
free=$(nvidia-smi -i "$S11_GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
anon=$(awk '$1 == "anon" {print $2}' /sys/fs/cgroup/memory.stat)
oom=$(awk '$1 == "oom_kill" {print $2}' /sys/fs/cgroup/memory.events)
[[ -z "$apps" && "$free" =~ ^[0-9]+$ && "$free" -ge 40960 && "$anon" -lt 200000000000 && "$oom" == 0 ]]
python - "$QUESTIONS" "$STAGE_A" "$UG" "$INPUT" <<'PY'
import json, sys
from pathlib import Path
from scripts.s11_m_gate import reduced_design, rows
from seahaze.constants import SOURCE_RULES
questions, summary, gate, output = map(Path, sys.argv[1:])
check = json.loads(gate.read_text())
assert check['status'] == 'PASS' and check['bases'] == 60 and check['effective_bases'] == 55
assert check['fresh_checked_bases'] == 5 and 0 <= check['fresh_max_abs'] < 1e-2
effective = set(json.loads(summary.read_text())['sources'][SOURCE_RULES]['effective_ids'])
assert len(effective) == 55
selected = [q for q in reduced_design(rows(questions)) if q['notes']['m_k'] == 0
            and q['notes']['m_position'] == 2 and q['question_id'].rsplit('-m-', 1)[0] in effective]
assert selected
with output.open('x', encoding='utf-8') as handle:
    json.dump(selected[0], handle, ensure_ascii=False)
    handle.write('\n')
print('[m-smoke] selected one matched effective base', flush=True)
PY
printf '[m-smoke] wrapper_pid=%s gpu=%s commit=%s\n' "$$" "$S11_GPU" "$(git rev-parse HEAD)"
python scripts/s10_run.py --model "$S11_MODEL" --questions "$INPUT" --source rules \
  --no-controls --no-recall --score-mode independent --selfcheck-first 5 --out "$OUT" &
child=$!
printf '[m-smoke] worker_pid=%s\n' "$child"
wait "$child"
CUDA_VISIBLE_DEVICES="" python - "$OUT" "$U" "$INPUT" "$STAGE_A" "$GATE" <<'PY'
import json, sys
from pathlib import Path
from scripts.s11_m_gate import rows, validate
from seahaze.constants import SOURCE_RULES
run, u_run, inputs, summary, gate = map(Path, sys.argv[1:])
ids = [q['question_id'] for q in rows(inputs)]
effective = set(json.loads(summary.read_text())['sources'][SOURCE_RULES]['effective_ids'])
result = validate(run, u_run, ids, effective, fresh_count=1)
assert result['bases'] == result['m_u_matches'] == result['sign_checks'] == 1
with gate.open('x', encoding='utf-8') as handle:
    json.dump(result, handle, indent=2, allow_nan=False)
    handle.write('\n')
print('[m-smoke] PASS ' + json.dumps(result, allow_nan=False), flush=True)
PY
printf '[m-smoke] finished\n'
