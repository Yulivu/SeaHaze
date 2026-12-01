#!/bin/bash
set -euo pipefail

ROOT=/data/yuli/code/ACL_SeaHaze
PY=/data/yuli/envs/vllm/bin/python
MODEL=/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0
Q=/data/yuli/projects/ACL_SeaHaze/runs/s12/supp14-20261127-r1/t3_questions.jsonl
N=/data/yuli/projects/ACL_SeaHaze/runs/s18/s18-20261127-b-r1/s18_b_natural_private.jsonl
S=/data/yuli/projects/ACL_SeaHaze/runs/s21/data/scenarios_v2.jsonl
F=/data/yuli/runs/s22/s22-f-data-r1/s22_f_data.jsonl
OUT=/data/yuli/runs/s26/d16

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$ROOT:$ROOT/src"
mkdir -p "$OUT"

if [[ ! -f /data/yuli/runs/s26/theta2.json ]]; then
  "$PY" -m scripts.s26_theta2 \
    --b-d /data/yuli/runs/s24/s24-d-b.jsonl \
    --out /data/yuli/runs/s26/theta2.json
fi
THETA2=$("$PY" -c 'import json; print(json.load(open("/data/yuli/runs/s26/theta2.json"))["theta2"])')

if [[ ! -f "$OUT/d-f1/s26_d_metrics.json" ]]; then
  "$PY" -m scripts.s26_d_measure --category f1 --f-data "$F" \
    --model "$MODEL" --out "$OUT/d-f1"
fi
if [[ ! -f "$OUT/d-e8/s26_d_metrics.json" ]]; then
  "$PY" -m scripts.s26_d_measure --category e8 --questions "$Q" \
    --scenarios "$S" --model "$MODEL" --out "$OUT/d-e8"
fi
if [[ ! -f "$OUT/a/s26_d16_generation_metrics.json" ]]; then
  "$PY" -m scripts.s26_d16_generate --category a \
    --questions "$Q" --natural-raw "$N" --scenarios "$S" \
    --model "$MODEL" --theta2 "$THETA2" --out "$OUT/a"
fi
if [[ ! -f "$OUT/f1/s26_d16_generation_metrics.json" ]]; then
  "$PY" -m scripts.s26_d16_generate --category f1 \
    --questions "$Q" --natural-raw "$N" --scenarios "$S" --f-data "$F" \
    --model "$MODEL" --theta2 "$THETA2" --out "$OUT/f1"
fi
if [[ ! -f "$OUT/f8/s26_d16_generation_metrics.json" ]]; then
  "$PY" -m scripts.s26_d16_generate --category f8 \
    --questions "$Q" --natural-raw "$N" --scenarios "$S" --f-data "$F" \
    --d-f-target /data/yuli/runs/s24/s24-d-f-target.jsonl \
    --d-f-keep /data/yuli/runs/s24/s24-d-f-keep.jsonl \
    --model "$MODEL" --theta2 "$THETA2" --out "$OUT/f8"
fi
if [[ ! -f "$OUT/e8/s26_d16_generation_metrics.json" ]]; then
  "$PY" -m scripts.s26_d16_generate --category e8 \
    --questions "$Q" --natural-raw "$N" --scenarios "$S" \
    --d-e "$OUT/d-e8/s26-d-e8.jsonl" \
    --model "$MODEL" --theta2 "$THETA2" --out "$OUT/e8"
fi
if [[ ! -f "$OUT/report.json" ]]; then
  "$PY" -m scripts.s26_d16_report \
    --a-existing /data/yuli/runs/s22/s22-a38-r1/responses_merged_private.jsonl \
    --a-new "$OUT/a/responses_private.jsonl" \
    --d-a /data/yuli/runs/s24/s24-d-a.jsonl \
    --f1-existing /data/yuli/runs/s22/s22-f38-r1-r1/responses_merged_private.jsonl \
    --f1-new "$OUT/f1/responses_private.jsonl" \
    --d-f1 "$OUT/d-f1/s26-d-f1.jsonl" \
    --f8-new "$OUT/f8/responses_private.jsonl" \
    --f8-existing /data/yuli/runs/s22/s22-f38-r8-r1/responses_merged_private.jsonl \
    --e8-new "$OUT/e8/responses_private.jsonl" \
    --e8-existing /data/yuli/runs/s22/s22-e38-r2/responses_merged_private.jsonl \
    --d-f8-target /data/yuli/runs/s24/s24-d-f-target.jsonl \
    --d-f8-keep /data/yuli/runs/s24/s24-d-f-keep.jsonl \
    --d-e8 "$OUT/d-e8/s26-d-e8.jsonl" \
    --theta2 "$THETA2" --out "$OUT/report.json"
fi
if [[ ! -f "$OUT/y_selection.json" ]]; then
  "$PY" - "$OUT/report.json" "$OUT/y_selection.json" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1]))
value = {
    "Y": report["Y_selection"]["Y"],
    "theta2": report["theta2"],
}
with open(sys.argv[2], "w") as handle:
    json.dump(value, handle)
PY
fi
