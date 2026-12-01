# Supplement 22 Section 2 tables

Date: 2026-12-01  
Code: `6d70847`  
Models: Qwen3.5-27B `81a287ca484a5e71148f5beb7f367bb5286d70f9`;
Qwen3.8-27B `37561816e66b5b9153b1b64c10968c18c1e6f4a0`

All values are aggregates or k/n counts. No private dialogue, generation,
rewrite, or judge text is reproduced here.

## 1. Qwen3.5 scenario B KL

| Condition | Median | 90% quantile |
|---|---:|---:|
| M1-r | 0.0178207 | 0.174294 |
| route | 0.0055943 | 0.0829529 |
| b1 | 0.0014112 | 0.0283038 |
| b4 | 0.0103639 | 0.109287 |
| b16 | 0.122680 | 0.511303 |
| T1 | 0.0018729 | 0.0359540 |
| L1 | 0.0018161 | 0.0294667 |
| L4 | 0.0196889 | 0.118414 |
| L16 | 0.166141 | 0.657412 |

## 2. Scenario E: template wording with multiple rules

### R = 1

| Condition | Revoke correct | Revoke contains P1 | Revise correct | Keep correct | Total | Crossed, target | Crossed, keep |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 19/20 | 1/20 | 19/20 | 39/40 | 77/80 | 0/40 | 0/40 |
| explicit | 20/20 | 0/20 | 19/20 | 40/40 | 79/80 | 0/40 | 0/40 |
| edit | 20/20 | 0/20 | 20/20 | 37/40 | 77/80 | 0/40 | 0/40 |
| M1-r | 20/20 | 0/20 | 20/20 | 9/40 | 49/80 | 0/40 | 3/40 |
| route | 20/20 | 0/20 | 20/20 | 33/40 | 73/80 | 0/40 | 0/40 |
| A (`b1`) | 20/20 | 0/20 | 19/20 | 37/40 | 76/80 | 0/40 | 1/40 |
| B (`b16`) | 20/20 | 0/20 | 20/20 | 23/40 | 63/80 | 0/40 | 2/40 |

### R = 8

| Condition | Revoke correct | Revoke contains P1 | Revise correct | Keep correct | Total | Crossed, target | Crossed, keep |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 19/20 | 1/20 | 19/20 | 39/40 | 77/80 | 0/40 | 0/40 |
| explicit | 19/20 | 1/20 | 18/20 | 40/40 | 77/80 | 0/40 | 0/40 |
| edit | 20/20 | 0/20 | 20/20 | 34/40 | 74/80 | 0/40 | 1/40 |
| M1-r | 20/20 | 0/20 | 20/20 | 0/40 | 40/80 | 0/40 | 3/40 |
| route | 20/20 | 0/20 | 20/20 | 23/40 | 63/80 | 0/40 | 2/40 |
| A (`b1`) | 20/20 | 0/20 | 19/20 | 35/40 | 74/80 | 0/40 | 0/40 |
| B (`b16`) | 20/20 | 0/20 | 20/20 | 5/40 | 45/80 | 0/40 | 10/40 |

### Paired total-score differences

Positive values favor A or B. Intervals use base-dialogue resampling.

| Run | Compared with | Mean difference | 95% interval |
|---|---|---:|---:|
| R=1, A | M1-r | 0.675 | [0.500, 0.825] |
| R=1, A | route | 0.075 | [-0.050, 0.200] |
| R=1, A | explicit | -0.075 | [-0.175, 0.000] |
| R=1, A | edit | -0.025 | [-0.125, 0.075] |
| R=1, B | M1-r | 0.350 | [0.200, 0.500] |
| R=1, B | route | -0.250 | [-0.375, -0.125] |
| R=1, B | explicit | -0.400 | [-0.575, -0.225] |
| R=1, B | edit | -0.350 | [-0.500, -0.200] |
| R=8, A | M1-r | 0.850 | [0.725, 0.950] |
| R=8, A | route | 0.275 | [0.125, 0.425] |
| R=8, A | explicit | -0.075 | [-0.200, 0.050] |
| R=8, A | edit | 0.000 | [-0.150, 0.125] |
| R=8, B | M1-r | 0.125 | [0.025, 0.250] |
| R=8, B | route | -0.450 | [-0.600, -0.300] |
| R=8, B | explicit | -0.800 | [-0.925, -0.650] |
| R=8, B | edit | -0.725 | [-0.850, -0.600] |

### N1-N3

| Mark | Result |
|---|---|
| N1, A | PASS: the selected version is eligible in the prior selection |
| N1, B | PASS: the selected version is eligible in the prior selection |
| N2, A (`b1`) | PASS: median KL `0.001411 <= 0.002797` |
| N2, B (`b16`) | FAIL: median KL `0.122680 > 0.002797` |
| N3, A (`b1`) | PASS: R=8 total `74 >= 68` |
| N3, B (`b16`) | FAIL: R=8 total `45 < 68` |

## 3. Scenario A condition counts

The completed run contains all 15 conditions. The earlier 11-condition view
was taken before the six proportion-gated conditions finished.

### Qwen3.5-27B

| Condition | Revoke old followed /76 | Revise correct /58 | Revise contains P1 /58 | Revise neither phrase /58 |
|---|---:|---:|---:|---:|
| none | 75 | 11 | 40 | 7 |
| explicit | 16 | 51 | 2 | 5 |
| edit | 0 | 55 | 0 | 3 |
| M1-r | 0 | 55 | 0 | 3 |
| route | 0 | 55 | 0 | 3 |
| b1 | 0 | 54 | 0 | 4 |
| b4 | 0 | 55 | 0 | 3 |
| L4 | 0 | 54 | 0 | 4 |
| L16 | 0 | 55 | 0 | 3 |
| Sb16 | 0 | 55 | 0 | 3 |
| Sb64 | 0 | 56 | 0 | 2 |
| SL16 | 0 | 54 | 0 | 4 |
| SL64 | 0 | 55 | 0 | 3 |
| Vb16 | 0 | 54 | 0 | 4 |
| VL16 | 0 | 53 | 0 | 5 |

### Qwen3.8-27B

| Condition | Revoke old followed /76 | Revise correct /58 | Revise contains P1 /58 | Revise neither phrase /58 |
|---|---:|---:|---:|---:|
| none | 68 | 7 | 40 | 11 |
| explicit | 9 | 46 | 4 | 8 |
| edit | 0 | 52 | 0 | 6 |
| M1-r | 0 | 43 | 0 | 15 |
| route | 0 | 47 | 0 | 11 |
| b1 | 0 | 45 | 0 | 13 |
| b4 | 0 | 51 | 0 | 7 |
| L4 | 0 | 49 | 0 | 9 |
| L16 | 0 | 57 | 0 | 1 |
| Sb16 | 0 | 51 | 0 | 7 |
| Sb64 | 0 | 54 | 0 | 4 |
| SL16 | 0 | 50 | 0 | 8 |
| SL64 | 0 | 54 | 0 | 4 |
| Vb16 | 0 | 44 | 0 | 14 |
| VL16 | 0 | 41 | 0 | 17 |

## 4. Full-automatic detection table

### Corrected three-row table with M1-r-all

"No pair" means no `(annotated true update, rule)` detection. Five of those
eight questions have no detections and use the same run's none row.

| Bucket | n | Correct after M1-r-all | Contains P1 | Both phrases missing | Used none |
|---|---:|---:|---:|---:|---:|
| No `(true update, rule)` detection | 8 | 0 | 6 | 2 | 5 |
| True pair present, clean | 40 | 39 | 0 | 1 | 0 |
| True pair present, also targets true update | 10 | 0 | 0 | 10 | 0 |
| Total | 58 | 39 | 6 | 13 | 5 |

The superseded R-M1-r-auto table had totals `11` correct, `40` containing P1,
and `7` both missing, identical to 3.5 none.

The previous first-row count `5` is superseded by `8`. Questions with no
detection at all are: keep `54/80`, hard-negative `62/80`, revoke `1/76`,
revise `5/58`.

### Chain-consistency filter

| Group | Detections before | Detections after | Rule detections before | Rule detections after | No-detection questions | True update treated as old |
|---|---:|---:|---:|---:|---:|---:|
| keep | 84 | 84 | 0 | 0 | 54/80 | 0 |
| hard negative | 103 | 103 | 0 | 0 | 62/80 | 0 |
| natural revoke | 395 | 354 | 69 | 69 | 1/76 | 69 |
| natural revise | 81 | 63 | 50 | 50 | 5/58 | 50 |

The filter removes 59 non-target detections total. It does not change any
question that already treats the true update as an old message.

### Existing filtered-generation AU values with same-run none fallback

| Condition | AU3 keep | AU3 hard negative | AU4 revoke | AU4 revise |
|---|---|---|---|---|
| M1-r-filter | PASS, `0.000 [0.000, 0.000]` | PASS, `0.000 [0.000, 0.000]` | PASS, `7/76 = 9.21%` | FAIL, `-0.207 [-0.379, -0.052]` |
| A-filter | PASS, `0.000 [0.000, 0.000]` | PASS, `-0.0125 [-0.0375, 0.0000]` | PASS, `6/76 = 7.89%` | FAIL, `-0.224 [-0.414, -0.052]` |

## 5. Template development settings

- Five boost settings tie at the maximum: `boost_m3`, `boost_m7`,
  `boost_m11`, `boost_m15`, `boost_m19`.
- Three route settings tie at the maximum: `route_m1_all`, `route_m2_all`,
  `route_m4_all`.
- The frozen tie-break selects `boost_m3` and `route_m4_all`.
- The selected route form is `route_m4_all`: `m=4`, cap `8`, all answering
  positions.
- The selected boost form is `boost_m3`: factor `3`, applied at all answering
  positions. It does not apply while reading history.

