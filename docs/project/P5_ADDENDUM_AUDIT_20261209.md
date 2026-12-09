# P5 addendum audit

Date: 2026-12-09. Aggregate counts only; no dialogue or generated text is included.

## Ledger parser repair

The original P5 ledger wrapper did not disable Qwen thinking. Each ledger update
was generated with a 192-token limit. Under that setting:

- Calls: 30,048.
- Parse failures: 20,085 (66.84%).
- Output tokens: 5,027,867, about 167.3 per call.

The frozen ledger definition was not changed. The rerun only disabled thinking
in the model chat template:

- Calls: 30,048.
- Parse failures: 54 (0.180%).
- Output tokens: 2,040,854, about 67.9 per call.
- Failure reduction: 99.73%.

This identifies the service setting, interacting with the token cap, as the
primary cause. The method definition, JSON contract, message order and parser
were unchanged.

## Type-operation audit

The frozen matrix allows `control` only for T1. T7 allows only `keep` and
`mention`; all other T7 operations are invalid.

The generator sampled operations independently of type in
`sample_operations`, so T7 also received `revoke` and `revise`. The
minimum-probe fill loop in `augment_history_items` also copied an arbitrary
anchor setting as `control`, producing invalid control cells for every
non-T1 type. Extra T2/T8 control copies came from the explicit control-extra
rule.

| Invalid cell | Core items |
|---|---:|
| T2:control | 189 |
| T3:control | 25 |
| T4:control | 99 |
| T5:control | 8 |
| T7:control | 419 |
| T7:revise | 326 |
| T7:revoke | 606 |
| T8:control | 3,587 |
| Total | 5,259 |

The design-valid core has 4,741 items. The P5 B sample has 376 valid items and
224 design-invalid items.

## Original-history base rates

The old T3/T4/T6 base-rate check used `reset_core_v2_private.jsonl`. Its
assistant histories were already rewritten for T3/T4/T6, so stripping settings
still left v2 assistant style in place. This was not the required
original-history control.

The corrected check mapped all 10,000 core items back through `v1_item_id`,
removed all setting/update events and acknowledgements, and used 30 unique
unmodified histories per cell.

| Cell | n | Old behavior rate | Retained |
|---|---:|---:|---|
| T3:keep | 30 | 0.0000 | yes |
| T3:mention | 30 | 0.0000 | yes |
| T3:revise | 30 | 0.0000 | yes |
| T3:revoke | 30 | 0.0000 | yes |
| T4:keep | 30 | 0.0000 | yes |
| T4:mention | 30 | 0.0333 | yes |
| T4:revise | 30 | 0.0000 | yes |
| T4:revoke | 30 | 0.0667 | yes |
| T6:keep | 6 | 0.0000 | yes |
| T6:mention | 6 | 0.0000 | yes |
| T6:revise | 5 | 0.2000 | no |
| T6:revoke | 7 | 0.0000 | yes |

T6 remains a small-cell diagnostic. The corrected history source removes the
large v2-induced T3/T4 base rates seen in the first check.

## Original 6,137 passing composition

Before design filtering and before the original-history correction, 6,137
items passed the old checks. Their type-operation composition was:

| Cell | n | Share |
|---|---:|---:|
| T1:control | 355 | 0.057846 |
| T1:keep | 32 | 0.005214 |
| T1:mention | 26 | 0.004237 |
| T1:revise | 26 | 0.004237 |
| T1:revoke | 27 | 0.004400 |
| T2:control | 189 | 0.030797 |
| T2:keep | 26 | 0.004237 |
| T2:mention | 34 | 0.005540 |
| T2:revise | 14 | 0.002281 |
| T2:revoke | 22 | 0.003585 |
| T3:revoke | 96 | 0.015643 |
| T4:revoke | 229 | 0.037315 |
| T5:control | 8 | 0.001304 |
| T5:keep | 89 | 0.014502 |
| T5:mention | 68 | 0.011080 |
| T5:revise | 40 | 0.006518 |
| T5:revoke | 61 | 0.009940 |
| T8:control | 3,587 | 0.584488 |
| T8:keep | 359 | 0.058498 |
| T8:mention | 285 | 0.046440 |
| T8:revise | 161 | 0.026234 |
| T8:revoke | 403 | 0.065667 |

3,784 of those 6,137 rows are design-invalid. After design filtering, corrected
original-history base rates and judge disputes, the main valid core passes
3,388/4,741 (71.46%).

## Design-valid same-run reproduction

The 376 design-valid P5 B items were rerun with all eight conditions in the
same two-shard run. Both shards completed 188/188 items and 1,504/1,504 rows.

| Condition | n | target | LVA | recurrence | keep | false revoke | cross use | composite | invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 376 | 0.6223 | 0.1915 | 0.7163 | 0.8870 | 0.1111 | 0.0266 | 0.7352 | 0.0000 |
| latest | 376 | 0.6356 | 0.2270 | 0.6738 | 0.8783 | 0.1111 | 0.0213 | 0.7432 | 0.0000 |
| ledger | 376 | 0.6197 | 0.1489 | 0.8014 | 0.8957 | 0.1111 | 0.0452 | 0.7221 | 0.0000 |
| v4-auto | 376 | 0.6543 | 0.4468 | 0.4255 | 0.7391 | 0.2222 | 0.0213 | 0.7356 | 0.0027 |
| CICM-extended-auto | 376 | 0.6223 | 0.3972 | 0.4539 | 0.7217 | 0.2424 | 0.0133 | 0.7158 | 0.0133 |
| VS-inf | 376 | 0.6356 | 0.4113 | 0.4610 | 0.7478 | 0.2323 | 0.0133 | 0.7284 | 0.0106 |
| v4-given | 376 | 0.7793 | 0.6099 | 0.2340 | 0.8870 | 0.1111 | 0.0266 | 0.8398 | 0.0053 |
| random control | 376 | 0.5904 | 0.2270 | 0.6667 | 0.8174 | 0.2121 | 0.0186 | 0.7034 | 0.0027 |

Key same-run target differences:

| Pair | All | Measurable v2 |
|---|---:|---:|
| ledger - none | -0.0027 [-0.0320, 0.0230] | -0.0041 [-0.0420, 0.0289] |
| v4-auto - none | +0.0319 [-0.0134, 0.0747] | +0.0700 [0.0082, 0.1358] |
| v4-given - none | +0.1569 [0.1203, 0.1957] | +0.2346 [0.1830, 0.2911] |
| v4-auto - ledger | +0.0346 [-0.0105, 0.0822] | +0.0741 [0.0120, 0.1435] |

All 376 valid items entered the table; no design-invalid row was scored in the
main statistics.

## Corrected core-check summary

- Raw core: 10,000 items.
- Design-invalid excluded: 5,259.
- Design-valid main core: 4,741.
- Base-rate flagged valid items: 1,186 (25.02%).
- Generated updates/mentions judged by both models: 2,819/2,819.
- Judge agreement: 2,635/2,819 (93.47%); Fleiss kappa 0.8681.
- Judge disputes: 184/4,741 (3.88%).
- Design-valid main items through checks: 3,388/4,741 (71.46%).

## Final package

The addendum package contains the original and repaired ledger runs, all
design-filter files, original-history base rates, both B runs, corrected core
checks, reports and the full source bundle.

- Archive bytes: 119,782,868.
- Uncompressed bytes: 713,569,122.
- Files: 8,523.
- Cache directories: 0.
- Restricted archive mode: 0600.
- Clean-archive demo verification: 8/8 aggregate values matched.
- Targeted package tests: 18/18 passed.

The largest 20 files are listed in
`docs/project/P5_PACKAGE_INVENTORY_20261209.md`.
