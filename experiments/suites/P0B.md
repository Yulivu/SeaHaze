# P0b Suite

These commands are templates. Do not run them until the Pro6000 contract is
approved and environment variables are set.

## Preflight

```bash
export CODE_ROOT="/home/wml/Yuli/ACL_SeaHaze"
export PROJECT_DATA="/data/yuli/projects/ACL_SeaHaze"
export RAW_DATA="/data/yuli/raw_data"
export SHARED_WEIGHTS="/data/yuli/weights"
bash "$CODE_ROOT/scripts/pro6000_preflight.sh"
```

## Environment

```bash
export PROJECT_DATA="/data/yuli/projects/ACL_SeaHaze"
bash "$CODE_ROOT/scripts/pro6000_bootstrap_env.sh"
```

## Assets

```bash
export HF_ENDPOINT=https://hf-mirror.com
"$PROJECT_DATA/envs/acl-seahaze/bin/python" \
  "$CODE_ROOT/scripts/pro6000_mirror_download.py" \
  --all \
  --interface "$PRO6000_PHYSICAL_INTERFACE" \
  --resolve-ip "$HF_MIRROR_IP" \
  --xethub-ip "$XETHUB_IP" \
  --cdn-ip "$CDN_LFS_US_IP" \
  --cdn-lfs-ip "$CDN_LFS_IP"
bash "$CODE_ROOT/scripts/fetch_patchkv.sh"
```

## Smoke

Run a two-question pipeline smoke on GPU0 or GPU1 after exporting the selected
GPU UUID as `CUDA_VISIBLE_DEVICES`. The smoke output must be written under
`$PROJECT_DATA/runs/smoke/<run-id>/`.
