# Supplement 34 Packaging Audit

Date: 2026-12-04

## Pre-Package Checks

### S33 long-reply generation length

The S33 quality metrics record `max_new_tokens = 160`, code commit
`9d27aeb11f3a53cb3a732175013bce3d10eb378b`, and the actual generated row lengths
reach 160. Section 1 therefore used the 160-token limit; it was not the old
48-token run.

| Condition | Maximum observed | Exactly 160 | Mean length | Median length |
| --- | ---: | ---: | ---: | ---: |
| none | 160 | 60 | 47.760 | 6 |
| CICM-extended-auto | 160 | 37 | 37.635 | 6 |
| OURS-auto | 160 | 40 | 38.155 | 7 |

The `47.76` mean is not a 48-token cap. The median reply is short while a
minority of replies reach the 160-token cap.

### Why Ji attention side notes differ between none and VS conditions

The two sides do not average the same key tokens or the same query positions.

- `none` captures only the final prompt query row. Its `old` key set is the
  union of all detected rules' old-action spans, so one aggregate value includes
  all eight rules together.
- VS conditions record each `(T, U)` link separately at every generated answer
  position. The stored value is averaged over link-layer-position entries, with
  each link contributing its own old-action attention rather than the union of
  all rules.

The roughly 15x gap is therefore a measurement-scope difference, not evidence
that the same attention rows changed by that ratio. No rerun was performed.

### Remote uncommitted files

Remote HEAD was `7a75d75a`. Tracked modified files were:

- `scripts/s16_attention.py`
- `scripts/s31_final.py`
- `scripts/s31_report.py`
- `scripts/s31_version.py`
- `tests/test_s31_version.py`

Remote untracked code files were:

- `scripts/run_s31_final.sh`
- `scripts/run_s33_attention.sh`
- `scripts/run_s33_multi.sh`
- `scripts/run_s33_quality.sh`
- `scripts/run_s35_all.sh`
- `scripts/run_s35_dev2.sh`
- `scripts/run_s35_multi.sh`
- `scripts/s32_cpu.py`
- `scripts/s32_g.py`
- `scripts/s32_selection_adapter.py`
- `scripts/s33_attention.py`
- `scripts/s33_common.py`
- `scripts/s33_multi.py`
- `scripts/s33_quality.py`
- `scripts/s33_report.py`
- `scripts/s35_common.py`
- `scripts/s35_dev2.py`
- `scripts/s35_multi.py`

One result-producing file exists only in the remote working tree in its used
form: `scripts/run_s31_final.sh`. The remote runnable version points to
`/data/yuli/runs/s31/freeze/method-freeze-v3.json`; the local committed version
at packaging time pointed to v2. The exact remote file is preserved in the
remote code tar archive and in the combined patch. The other 19 remote
untracked code blobs were found in the local Git object database.

The patch and exact untracked-code archive are under `patch/`.

### S35 Ji degeneration split

The three reason counts are not mutually exclusive. Empty replies are also
shorter than five tokens; here the empty count is zero in all conditions.

| Condition | Empty | Non-empty under 5 tokens | 4-gram repeated at least 3 times | Degenerate union | Median reply tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| none | 0 | 16 | 0 | 16 | 6 |
| VS-inf | 0 | 20 | 0 | 20 | 13 |
| OURS-v3 | 0 | 66 | 2 | 68 | 5 |
| VS-P | 0 | 58 | 0 | 58 | 6 |

## Inventory

The packaged A/B payload was measured before compression:

| Class | Files | Bytes | Size |
| --- | ---: | ---: | ---: |
| A, packaged | 42,496 | 487,276,182 | 464.7 MiB |
| B, packaged | 8,847 | 265,020,638 | 252.7 MiB |
| A+B total | 51,343 | 752,296,820 | 717.4 MiB |

The ready-to-tar staging tree, including the Git bundle, source/report archives,
environment records, tools, manifest inputs, and self-check, was 772,185,877
bytes before compression.

Known C-class sources not packaged:

| Source | Files | Bytes |
| --- | ---: | ---: |
| Qwen3.8-27B weights | 100 | 55,586,145,049 |
| Qwen3.5-27B weights | 76 | 55,586,198,762 |
| PIPPA source root | 12 | 256,851,646 |
| CICM source data root | 3 | 11,066,510 |

Excluded source paths inside the otherwise selected run trees:

| Reason | Files | Bytes |
| --- | ---: | ---: |
| Raw per-layer/per-head numeric tables, old bundles, caches, locks, temp files | 52 | 342,797,758 |
| Byte-identical worker copies whose merged file is retained | 19 | 137,927,889 |

The exact excluded path list is `excluded-source.tsv`. No source file in the run
roots was deleted or modified.

## Recovery Self-Check

The self-check used seed `20261204`, sampled five items from each of keep,
hard-negative, revoke, and revise, then ran `none` and VS-P on GPU1.

- `none`: 20/20 judgments matched.
- `VS-P`: 20/20 judgments matched.
- Overall: 40/40, agreement `1.0`.

The self-check output and scripts are in `selfcheck/` and `tools/`.

## Token Search

The A/B candidate tree was searched for common Hugging Face, OpenAI, GitHub,
Slack, AWS, and private-key token shapes. Matches found: **0**. No `.env` or
credential-named file was included.

## Result

A+B is below 1 GB, so packaging proceeded. No SHA256 was calculated or
reported.
