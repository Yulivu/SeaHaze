#!/usr/bin/env bash
# Do not compete with the running 27B/T/M queues; validate each before starting.
set -euo pipefail

source /data/yuli/code/ACL_SeaHaze/scripts/b300_env.sh
export PYTHONPATH="$CODE_ROOT/src"
cd "$CODE_ROOT"
P="$PROJECT_DATA"
GPU=GPU-95f7bed8-be93-501d-b266-59504ed186d8
MODEL=/data/yuli/models/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218
RULES="$P/data/processed/s10_p_rules_questions.jsonl"
DATA="$P/data/processed/p0b_questions.jsonl"
A="$P/runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json"
U="$P/runs/s10/analysis/u_rules_paraphrase_v3.json"
DET="$P/runs/s10/u-r1/detector_rules.jsonl"
U_SMOKE="$P/runs/s10/u-generation-smoke-r1/results.jsonl"
U_OUT="$P/runs/s10/u-generation-r1/results.jsonl"
T_SMOKE="$P/runs/s10/p-thinking-smoke-r1/results.jsonl"
T_OUT="$P/runs/s10/p-thinking-r1/results.jsonl"
SUMMARY="$P/runs/s10/analysis/u_generation_thinking_r1.json"
M_ANALYSIS="$P/runs/s10/analysis/m_corrected_r1.json"
T_ANALYSIS="$P/runs/s10/analysis/t_rules_r1.json"

run_step() {
  local label="$1" output="$2" device="$3" step_pid
  shift 3
  "$@" &
  step_pid=$!
  printf '[step] name=%s pid=%s gpu=%s log=%s output=%s commit=%s\n' \
    "$label" "$step_pid" "$device" "$P/logs/s10_generation_thinking_after_queues.log" \
    "$output" "$(git rev-parse HEAD)"
  wait "$step_pid"
}

printf '[deferred] pid=%s gpu=%s log=%s commit=%s\n' "$$" "$GPU" \
  "$P/logs/s10_generation_thinking_after_queues.log" "$(git rev-parse HEAD)"
for name in s10_27b_r1 s10_t_natural_after_27b s10_t_ledger_after_natural s10_m_v2_after_m; do
  pid=$(<"$P/logs/$name.pid")
  [[ "$pid" =~ ^[0-9]+$ ]] || { echo "invalid PID for $name" >&2; exit 1; }
  printf '[deferred] wait %s pid=%s\n' "$name" "$pid"
  while kill -0 "$pid" 2>/dev/null; do sleep 60; done
done

[[ $(grep -Fxc '[s10] finished' "$P/logs/s10_27b_r1.log") -eq 3 ]] || {
  echo '27B queue did not finish all sources; inspect and resume it first' >&2; exit 1;
}
[[ $(wc -l < "$P/runs/s10/m-r2-corrected/rules.jsonl") -eq 360 ]] || { echo 'M v2 incomplete' >&2; exit 1; }
grep -Fqx '[s10] finished' "$P/logs/s10_m_v2_after_m.log" || { echo 'M v2 failed' >&2; exit 1; }
for path in "$P/runs/s10/t-natural-r1/rules.jsonl" "$P/runs/s10/t-ledger-full-r1/rules.jsonl" \
            "$P/runs/s10/t-ledger-last8-r1/rules.jsonl"; do
  [[ $(wc -l < "$path") -eq 60 ]] || { echo "T output incomplete: $path" >&2; exit 1; }
done
[[ "$CUDA_VISIBLE_DEVICES" == "$GPU" ]] || { echo 'unexpected GPU selection' >&2; exit 1; }
free_mib=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
anon=$(awk '$1 == "anon" {print $2}' /sys/fs/cgroup/memory.stat)
[[ "$free_mib" =~ ^[0-9]+$ && "$free_mib" -ge 40960 ]] || { echo 'GPU1 memory headroom' >&2; exit 1; }
[[ "$anon" =~ ^[0-9]+$ && "$anon" -lt 200000000000 ]] || { echo 'cgroup anon limit' >&2; exit 1; }
printf '[deferred] ready pid=%s gpu=%s free_mib=%s anon=%s commit=%s\n' \
  "$$" "$GPU" "$free_mib" "$anon" "$(git rev-parse HEAD)"

if [[ ! -e "$M_ANALYSIS" ]]; then
  run_step m-analysis "$M_ANALYSIS" CPU python scripts/s10_analyze_m.py \
    --original "$P/runs/s10/m-r2-corrected/rules.jsonl" \
    --questions "$P/data/processed/s10_m_questions_v2.jsonl" \
    --u-rules "$P/runs/s10/u-r1/rules.jsonl" --u-analysis "$U" --out "$M_ANALYSIS"
else
  echo "[deferred] preserve existing M analysis: $M_ANALYSIS"
fi
if [[ ! -e "$T_ANALYSIS" ]]; then
  run_step t-analysis "$T_ANALYSIS" CPU python scripts/s10_analyze_t.py \
    --natural "$P/runs/s10/t-natural-r1/rules.jsonl" \
    --ledger-full "$P/runs/s10/t-ledger-full-r1/rules.jsonl" \
    --ledger-last8 "$P/runs/s10/t-ledger-last8-r1/rules.jsonl" \
    --ledgers "$P/runs/s10/t-ledger-build-r1/ledgers.jsonl" --u-analysis "$U" --out "$T_ANALYSIS"
else
  echo "[deferred] preserve existing T analysis: $T_ANALYSIS"
fi
run_step combination-invariants none CPU env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q tests/test_s10_combination_invariants.py
run_step u-generation-smoke "$U_SMOKE" "$GPU" python scripts/s10_generate_u.py \
  --model "$MODEL" --questions "$RULES" --detector "$DET" \
  --u-analysis "$U" --out "$U_SMOKE" --limit 1
python - "$U_SMOKE" <<'PY'
import json, math, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
assert len(rows) == 5 and len({r['arm'] for r in rows}) == 5
assert all(r['generated_tokens'] > 0 and math.isfinite(r['full_mean_log_likelihood']) for r in rows)
print('[u-generation-smoke] PASS', flush=True)
PY
run_step u-generation "$U_OUT" "$GPU" python scripts/s10_generate_u.py \
  --model "$MODEL" --questions "$RULES" --detector "$DET" \
  --u-analysis "$U" --out "$U_OUT"
[[ $(wc -l < "$U_OUT") -eq 300 ]] || { echo 'U generation incomplete' >&2; exit 1; }

for source in rules lme_oracle; do
  run_step "thinking-smoke-$source" "$T_SMOKE" "$GPU" python scripts/s10_thinking.py \
    --model "$MODEL" --rules "$RULES" --questions "$DATA" \
    --stage-a-summary "$A" --out "$T_SMOKE" --only-source "$source" --limit 1
done
python - "$T_SMOKE" <<'PY'
import json, math, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
assert {r['source'] for r in rows} == {'ritual_rules', 'knowledge_update_oracle'}
assert all(r['thought_tokens'] > 0 and math.isfinite(r['margin']) for r in rows)
print('[thinking-smoke] PASS', flush=True)
PY
run_step thinking "$T_OUT" "$GPU" python scripts/s10_thinking.py \
  --model "$MODEL" --rules "$RULES" --questions "$DATA" \
  --stage-a-summary "$A" --out "$T_OUT"
run_step summarize "$SUMMARY" CPU python scripts/s10_summarize_generation_thinking.py \
  --generation "$U_OUT" --thinking "$T_OUT" \
  --stage-a-summary "$A" --out "$SUMMARY"
printf '[deferred] finished pid=%s gpu=%s summary=%s commit=%s\n' "$$" "$GPU" "$SUMMARY" "$(git rev-parse HEAD)"
