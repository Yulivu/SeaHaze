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
