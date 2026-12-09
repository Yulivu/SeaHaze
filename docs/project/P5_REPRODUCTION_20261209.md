# ACL_SeaHaze P5 reproduction guide

This bundle preserves the P5 code history, private result rows, P5 B sample,
detections, ledgers, score aggregates, core checks, demo inputs/results, forum
cleaning pilot, reports, and the minimum runtime manifest. It does not contain
model weights, credentials, caches, or raw attention tensors.

The package contains private dialogue and generated text. Treat it as
controlled research data; it is not a publicly redistributable source-data
release.

## Frozen boundaries

- Primary method: `method-freeze-v4`.
- Do not change v4, thresholds, prompts, conditions, or seeds.
- Use GPU1 only. Do not inspect or modify GPU0.
- Do not call an external API.
- Do not delete `.done`, `.dead`, `.ready`, checkpoints, or private rows.

## Environment

- Python 3.10 runtime.
- PyTorch 2.13.0+cu130.
- Transformers 5.17.0.
- vLLM 0.31.0.
- CUDA 13.0.
- Qwen model revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.
- Gemma model revision `842da3794eaa0b77d5f08bae87a17459d91ff475`.

The complete package list is in `environment/pip-freeze.txt`.

## Restore

1. Extract the archive into a new work directory.
2. Clone `source/ACL_SeaHaze-all.bundle` as `ACL_SeaHaze`.
3. Verify the bundle and confirm tags `method-freeze-v1` through
   `method-freeze-v4`.
4. Create a Python 3.10 environment from the recorded package list.
5. Restore the packaged `runs/` tree to the run root or update the path
   variables in the P5 wrappers without changing any experimental setting.
6. Download the Qwen and Gemma revisions above.

## Commands

Run from the cloned repository with:

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
export RESET_ALLOW_LOCAL_MODEL=1
export CUDA_VISIBLE_DEVICES=1
```

Sample the 600-item core reproduction:

```bash
python scripts/reset_p5_b_sample.py \
  --items runs/p4/f2/final/reset_core_v2_private.jsonl \
  --out runs/p5/b/sample --total 600 --seed 20261209
```

Run D-1 detection:

```bash
python scripts/reset_s6_detect.py \
  --items runs/p5/b/sample/p5_b_items_private.jsonl \
  --model <qwen-model-dir> \
  --out runs/p5/b/detect \
  --threshold -2.0 --batch-size 16 --execute
```

Build the ledger and the eight-condition reproduction:

```bash
bash scripts/run_p5_b_ledger_after_detect.sh
bash scripts/run_p5_b_hf_after_ledger.sh
```

Score the same-run reproduction:

```bash
python scripts/reset_p5_b_report.py \
  --items runs/p5/b/sample/p5_b_items_private.jsonl \
  --responses runs/p5/b/run/shard0/p5_b_rows_private.jsonl \
  --responses runs/p5/b/run/shard1/p5_b_rows_private.jsonl \
  --phrase-table data/reset/phrase_table_draft_v1.json \
  --dev-report runs/p4/main/report/p4_main_report.json \
  --out runs/p5/b/report
```

Run core base-rate and judge checks:

```bash
bash scripts/run_p5_core_checks.sh
```

Recompute the saved demo aggregate:

```bash
python scripts/reset_p5_demo_gate.py \
  --demo-items runs/p1/s7/s7_items_private.jsonl \
  --api-rows runs/p1/s7/api_full/s1_api_rows_private.jsonl \
  --model-rows qwen=runs/p1/s5/qwen_v3/behavior_rows_private.jsonl \
  --model-rows gemma=runs/p1/s5/gemma_v3/behavior_rows_private.jsonl \
  --model-rows mistral=runs/p1/s5/mistral_v3/behavior_rows_private.jsonl \
  --out <new-demo-output>

python scripts/verify_p5_demo_gate.py \
  --actual <new-demo-output>/demo_gate_report.json \
  --expected runs/p5/demo_gate/demo_gate_report.json \
  --out <new-demo-output>/verification.json
```

Run the forum cleaning pilot:

```bash
python scripts/reset_p5_forum_clean_pilot.py \
  --dataset <one-on-one-parquet-shard> \
  --tokenizer <qwen-model-dir> \
  --out <new-pilot-output> --limit 25
```

Run the addendum audit:

```bash
python scripts/reset_p5_design_filter.py \
  --items runs/p4/f2/final/reset_core_v2_private.jsonl \
  --out runs/p5/core_design_filter

bash scripts/run_p5_b_ledger_rerun.sh
bash scripts/run_p5_raw_base_rate.sh
bash scripts/run_p5_b_valid_hf.sh

python scripts/merge_p5_base_metrics.py \
  --original runs/p5/core_checks/base/s4_base_rate_metrics.json \
  --raw-history runs/p5/core_checks_raw_history/p5_raw_base_rate_metrics.json \
  --out runs/p5/core_checks/base/s4_base_rate_metrics_with_raw_history.json
```

The addendum report records the design-invalid exclusions, parser repair,
original-history base rates, and design-valid same-run table.

## Table Map

| Table or report | Source command |
|---|---|
| P5 core composition | `scripts/reset_p5_core_composition.py` |
| P5 B detection metrics | `scripts/reset_s6_detect.py` |
| P5 B ledger metrics | `scripts/reset_s6b_vllm.py` |
| P5 B same-run table | `scripts/reset_p5_b_report.py` |
| Core base-rate/judge checks | `scripts/run_p5_core_checks.sh` |
| Demo aggregate | `scripts/reset_p5_demo_gate.py` and verifier above |
| Forum pilot | `scripts/reset_p5_forum_clean_pilot.py` |
| Design-valid addendum | `scripts/reset_p5_design_filter.py`, raw-history wrapper, valid HF wrapper |

The measured GPU time is recorded in the run logs and final P5 report. The
package deliberately avoids checksum reporting.
