#!/usr/bin/env bash
# Source this on the Haiyi B300 host. Only GPU1 is ours; GPU0 runs Haiyi's vLLM.
# Do not use port 8080. Nothing here touches system Python or CUDA.
export CODE_ROOT=/data/yuli/code/ACL_SeaHaze
export PROJECT_DATA=/data/yuli/projects/ACL_SeaHaze
export RAW_DATA=/data/yuli/raw_data
export SHARED_WEIGHTS=/data/yuli/models
export HF_HOME=/data/yuli/projects/ACL_SeaHaze/cache/huggingface
export HF_HUB_OFFLINE=1
export ACL_GPU1_UUID="${ACL_GPU1_UUID:-GPU-95f7bed8-be93-501d-b266-59504ed186d8}"
export CUDA_VISIBLE_DEVICES="$ACL_GPU1_UUID"
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# shellcheck disable=SC1091
source /data/yuli/envs/acl-seahaze/bin/activate
