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

## Formal run order after approval

```bash
eval "$(
  "$PROJECT_DATA/envs/acl-seahaze/bin/python" \
    "$CODE_ROOT/scripts/select_pro6000_gpu.py" --shell
)"
```

Stage A is the only first compute stage. It selects the PIPPA refusal records
and performs the 50-message refusal check before scoring:

```bash
"$PROJECT_DATA/envs/acl-seahaze/bin/python" -m seahaze.cli stage-a \
  --model "$PROJECT_DATA/models/staging/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218" \
  --prepared "$PROJECT_DATA/data/processed/p0b_questions.jsonl" \
  --pippa "$RAW_DATA/pippa/6412b0cae4d879b678e7a33df3ba076b9581f4d4/pippa_deduped.jsonl" \
  --sources ritual_rules pippa_state knowledge_update_oracle knowledge_update_distractor \
  --output "$PROJECT_DATA/runs/stage_a/<run-id>"
```

After each stage, run the gate. Exit code `2` stops the sequence:

```bash
"$PROJECT_DATA/envs/acl-seahaze/bin/python" \
  "$CODE_ROOT/scripts/decide_from_csv.py" \
  "$PROJECT_DATA/runs/stage_a/<run-id>" --stage a --require-pass
```

If only one allowed GPU has headroom, run A -> B -> C -> D serially. If two
do, run A on one and Batch-1 B2/SQuAD checks on the other. B1 is Batch 2.
Never use GPU2/GPU3.
