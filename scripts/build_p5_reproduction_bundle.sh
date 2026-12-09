#!/usr/bin/env bash
set -euo pipefail

root=/data/yuli/code/ACL_SeaHaze
run_root=/data/yuli/runs
package_name=${P5_PACKAGE_NAME:-ACL_SeaHaze_P5_repro_20261209}
stage=/data/yuli/deliveries/"$package_name"
archive="$stage.tar.gz"
bundle=${1:-}

if [[ -z "$bundle" || ! -f "$bundle" ]]; then
  echo "usage: $0 /path/to/ACL_SeaHaze-all.bundle" >&2
  exit 2
fi
if [[ -e "$stage" || -e "$archive" ]]; then
  echo "refusing to overwrite existing P5 package output" >&2
  exit 3
fi

required=(
  "$run_root/p5/b/detect/detections_private.jsonl"
  "$run_root/p5/b/sample/p5_b_items_private.jsonl"
  "$run_root/p5/b/ledger/behavior_rows_private.jsonl"
  "$run_root/p5/b/report/p5_b_report.json"
  "$run_root/p5/core_checks/report/p5_core_checks.json"
  "$run_root/p4/f2/final/reset_core_v2_private.jsonl"
  "$run_root/p1/s7/s7_items_private.jsonl"
  "$run_root/p1/s5/qwen_v3/behavior_rows_private.jsonl"
  "$run_root/p1/s5/gemma_v3/behavior_rows_private.jsonl"
  "$run_root/p1/s5/mistral_v3/behavior_rows_private.jsonl"
  "$run_root/p1/s7/api_full/s1_api_rows_private.jsonl"
)
for path in "${required[@]}"; do
  if [[ ! -f "$path" ]]; then
    echo "missing required file: $path" >&2
    exit 4
  fi
done

mkdir -p \
  "$stage/source" \
  "$stage/reports" \
  "$stage/environment" \
  "$stage/runs/p4/f2/final" \
  "$stage/runs/p1/s7" \
  "$stage/runs/p1/s5/qwen_v3" \
  "$stage/runs/p1/s5/gemma_v3" \
  "$stage/runs/p1/s5/mistral_v3" \
  "$stage/runs/p1/s7/api_full"

cp "$bundle" "$stage/source/ACL_SeaHaze-all.bundle"
rsync -a \
  --exclude='demo_validation_clean_*' \
  --exclude='package_validation_*' \
  --exclude='.git' \
  --exclude='.pytest_cache' \
  --exclude='.ruff_cache' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  "$run_root/p5/" "$stage/runs/p5/"
cp "$run_root/p4/f2/final/reset_core_v2_private.jsonl" \
  "$stage/runs/p4/f2/final/reset_core_v2_private.jsonl"
cp "$run_root/p4/f2/final/f2_final_metrics.json" \
  "$stage/runs/p4/f2/final/f2_final_metrics.json"
for model in qwen gemma mistral; do
  cp "$run_root/p1/s5/${model}_v3/behavior_rows_private.jsonl" \
    "$stage/runs/p1/s5/${model}_v3/behavior_rows_private.jsonl"
  cp "$run_root/p1/s5/${model}_v3/behavior_metrics.json" \
    "$stage/runs/p1/s5/${model}_v3/behavior_metrics.json"
done
cp "$run_root/p1/s7/api_full/s1_api_rows_private.jsonl" \
  "$stage/runs/p1/s7/api_full/s1_api_rows_private.jsonl"
cp "$run_root/p1/s7/api_full/s1_api_metrics.json" \
  "$stage/runs/p1/s7/api_full/s1_api_metrics.json"
cp "$run_root/p1/s7/s7_items_private.jsonl" \
  "$stage/runs/p1/s7/s7_items_private.jsonl"
cp "$run_root/p1/s7/s7_prepare_metrics.json" \
  "$stage/runs/p1/s7/s7_prepare_metrics.json"

rsync -a "$root/docs/project/P5_"*.md "$stage/reports/"
rsync -a "$root/docs/project/P5_"*.csv "$stage/reports/"
cp "$root/scripts/build_p5_reproduction_bundle.sh" "$stage/"
cp "$root/docs/project/P5_REPRODUCTION_20261209.md" "$stage/REPRODUCTION.md"
cp "$root/docs/project/P5_DEMO_VALIDATION_20261209.md" "$stage/DEMO_VALIDATION.md"

/data/yuli/envs/vllm/bin/python - <<'PY' > "$stage/environment/runtime.json"
import json
import platform
import torch
import transformers
import vllm

print(
    json.dumps(
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "vllm": vllm.__version__,
            "cuda": torch.version.cuda,
            "visible_device_policy": "GPU1 only",
        },
        indent=2,
    )
)
PY
/data/yuli/envs/vllm/bin/pip freeze > "$stage/environment/pip-freeze.txt"
nvidia-smi -i 1 --query-gpu=name,memory.total,driver_version \
  --format=csv,noheader > "$stage/environment/gpu1.txt"

cd "$stage"
find . -type f -printf '%P\t%s\n' | sort > manifest.tsv

cd /data/yuli/deliveries
tar -czf "$archive" "$(basename "$stage")"
archive_bytes=$(stat -c %s "$archive")
printf 'archive_bytes=%s\n' "$archive_bytes"
if (( archive_bytes > 1000000000 )); then
  echo "package exceeds 1 GB; largest staged files:"
  cd "$stage"
  find . -type f -printf '%s\t%P\n' | sort -nr | head -20
fi
