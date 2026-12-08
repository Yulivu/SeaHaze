# P3 second-tier results

Date: 2026-12-08

## All-dev condition table

All rows are n=489 unless marked otherwise.

| Condition | Target |
|---|---:|
| none | .4519 |
| latest | .4683 |
| explicit | .4765 |
| ledger | .4969 |
| v4-auto | .5256 |
| v4-given | .6299 |
| CICM-original | .4724 |
| CICM-extended | .5031 |
| rewrite-auto | .4601 |
| VS-inf | .5112 |
| InstABoost | .4683 |
| V-Steer-given | .5787 |

These rows come from several process runs; only comparisons from the same run
are used for method conclusions.

## C on all dev

| Condition | Target |
|---|---:|
| ledger | .5153 |
| ledger+g4 | .5174 |
| ledger+g16 | .5174 |
| v4-auto | .5153 |
| ledger+v4 | .5521 |

## S12 whole-rule span

| Condition | Target |
|---|---:|
| none | .4167 |
| V-Steer whole-rule | .5567 |
| v4-given | .5667 |

V-Steer whole-rule minus none: `+0.1400 [0.1010, 0.1840]`.
V-Steer whole-rule minus v4-given: `-0.0100 [-0.0332, 0.0110]`.

## dev-v2 supplementary comparisons

On the 177 changed dev-v2 histories:

| Condition | Target |
|---|---:|
| none | .4859 |
| V-Steer-given | .5028 |
| v4-given | .6271 |
| InstABoost | .5254 |

## dev-v2 other response models

| Model | none | latest | latest-none |
|---|---:|---:|---:|
| Qwen | .4859 | .4915 | +.0056 |
| Gemma | .5367 | .5367 | .0000 |
| Mistral | .4011 | .4237 | +.0226 |

Mistral invalid rate was high (`0.3446` none, `0.3051` latest).

S11b remains in progress at report creation; 950/1,145 rows are complete.

