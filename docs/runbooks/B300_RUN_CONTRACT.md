# B300 run contract (Haiyi, vast.ai container)

Status: environment ready, no experiment started. Stage D / Supplement 5 need user approval
(Stage D is currently ineligible: ritual B3 failed in the independent recompute).

## Host policy (2026-11-24)
- From now on all new work runs only on this Haiyi B300 host. Pro6000 is no longer used for new runs.
- Existing Pro6000 data and Batch 1 results stay where they are, read-only reference. Nothing there is deleted or changed.
- Pro6000 code and scripts (LD_PRELOAD CUDA overrides, GPU0/1 scheduler) do not apply here.
- Only models and datasets in this contract are present. Added later: `qwen3.5-27b` at revision `81a287c` (not yet checked against the patch code).

## Access and limits
- SSH alias `haiyi-b300` (key `~/.ssh/id_ed25519_haiyi`). Do not change SSH or auth settings.
- Only GPU1: `CUDA_VISIBLE_DEVICES=GPU-95f7bed8-be93-501d-b266-59504ed186d8`.
- GPU0 runs Haiyi's vLLM (127.0.0.1:8080). Never touch it or use that port.
- Only write under `/data/yuli`. `/` is a 100G ephemeral overlay; `/data` is the persistent volume.

## Layout
- Code: `/data/yuli/code/ACL_SeaHaze` (fast-forwarded from local git bundles, no push)
- venv: `/data/yuli/envs/acl-seahaze` (python 3.10, separate from Haiyi's env)
- Raw data: `/data/yuli/raw_data/<id>/<revision>/`
- Models: `/data/yuli/models/<name>/<revision>/` (not `/data/yuli/weights`)
- Project data: `/data/yuli/projects/ACL_SeaHaze/{data,runs,logs,cache,artifacts}`
- PatchKV `fd9f490` under `artifacts/third_party/PatchKV/`
- Prepared questions and Stage A r3 outputs copied from Pro6000.

## Environment
- `source scripts/b300_env.sh` sets paths, GPU1, HF offline and activates the venv.
- torch 2.14.1+cu130, transformers 4.57.1; freeze in `artifacts/pip-freeze-b300.txt`.
- No LD_PRELOAD CUDA overrides (those are Pro6000-only).

## Checks done
- pytest 20 passed; Qwen3-8B smoke on GPU1 passed (`runs/b300_smoke/gpu_smoke_qwen3_8b.json`).
- PatchKV B2 equivalence on B300: passed, max relative error 4.06e-4 over 36 layers.
- Downloads match Pro6000 snapshot manifests (revisions pinned in `scripts/b300_download_assets.py`).
