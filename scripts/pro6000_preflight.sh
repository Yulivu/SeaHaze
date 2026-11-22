#!/usr/bin/env bash
set -euo pipefail

: "${CODE_ROOT:?CODE_ROOT must be set}"
: "${PROJECT_DATA:?PROJECT_DATA must be set}"
: "${RAW_DATA:?RAW_DATA must be set}"
: "${SHARED_WEIGHTS:?SHARED_WEIGHTS must be set}"

hostname
date "+%F %T %z"
whoami
free -h
df -h /data/yuli "$HOME"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
git -C "$CODE_ROOT" status --short
git -C "$CODE_ROOT" rev-parse HEAD
test -d "$PROJECT_DATA"
test -d "$RAW_DATA"
test -d "$SHARED_WEIGHTS"
