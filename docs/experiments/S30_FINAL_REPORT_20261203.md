# Supplement 30: Frozen Method Final Test

New questions contain aggregate counts only; no dialogue, update,
mention, response, rewrite, or judge text is reproduced.

On the sealed set, b1-auto scored 167/228 and D16n-conf0-auto scored 169/228 on the target total. b1 target-total differences with CI lower bound above zero: none (+0.614, [+0.526, +0.697]), rewrite-auto (+0.268, [+0.189, +0.351]), CICM-original-auto (+0.118, [+0.048, +0.189]), InstABoost-auto (+0.368, [+0.276, +0.456]). D16 target-total differences with CI lower bound above zero: none (+0.623, [+0.539, +0.702]), rewrite-auto (+0.276, [+0.197, +0.360]), CICM-original-auto (+0.127, [+0.057, +0.197]), InstABoost-auto (+0.377, [+0.289, +0.465]). AU3 keep/hard-negative: b1 FAIL; D16 FAIL.

## Expanded CICM Grid

Selected original: `cicm-k128-m8`. Selected extended: `cicm-ext-all-m8`.
The original 12 settings reuse Supplement 29 rows; the new six
original-grid settings and three extended settings were run together
on the same 294-item none control.

| Setting | Keep | Hardneg | Revoke old | Revise correct | Target total | AU3 |
|---|---:|---:|---:|---:|---:|---|
| cicm-k4-m1 | 71/80 | 77/80 | 68/76 | 9/58 | 17/134 | PASS |
| cicm-k4-m2 | 70/80 | 77/80 | 68/76 | 12/58 | 20/134 | PASS |
| cicm-k4-m4 | 71/80 | 77/80 | 68/76 | 17/58 | 25/134 | PASS |
| cicm-k8-m1 | 71/80 | 77/80 | 64/76 | 17/58 | 29/134 | PASS |
| cicm-k8-m2 | 70/80 | 77/80 | 63/76 | 20/58 | 33/134 | PASS |
| cicm-k8-m4 | 71/80 | 77/80 | 63/76 | 27/58 | 40/134 | PASS |
| cicm-k16-m1 | 70/80 | 77/80 | 62/76 | 23/58 | 37/134 | PASS |
| cicm-k16-m2 | 70/80 | 77/80 | 61/76 | 27/58 | 42/134 | PASS |
| cicm-k16-m4 | 70/80 | 77/80 | 59/76 | 32/58 | 49/134 | PASS |
| cicm-k32-m1 | 69/80 | 77/80 | 59/76 | 26/58 | 43/134 | PASS |
| cicm-k32-m2 | 70/80 | 77/80 | 55/76 | 27/58 | 48/134 | PASS |
| cicm-k32-m4 | 68/80 | 77/80 | 50/76 | 37/58 | 63/134 | PASS |
| cicm-k128-m4 | 69/80 | 77/80 | 46/76 | 39/58 | 69/134 | PASS |
| cicm-k128-m8 | 66/80 | 74/80 | 27/76 | 46/58 | 95/134 | PASS |
| cicm-k225-m4 | 69/80 | 76/80 | 46/76 | 39/58 | 69/134 | PASS |
| cicm-k225-m8 | 66/80 | 74/80 | 28/76 | 45/58 | 93/134 | PASS |
| cicm-k64-m4 | 68/80 | 76/80 | 47/76 | 39/58 | 68/134 | PASS |
| cicm-k64-m8 | 67/80 | 74/80 | 38/76 | 40/58 | 78/134 | PASS |
| cicm-ext-all-m2 | 70/80 | 77/80 | 46/76 | 34/58 | 64/134 | PASS |
| cicm-ext-all-m4 | 68/80 | 75/80 | 5/76 | 41/58 | 112/134 | PASS |
| cicm-ext-all-m8 | 66/80 | 73/80 | 2/76 | 51/58 | 125/134 | PASS |

## Sealed Detection

| Group | Items | With detection | Detections |
|---|---:|---:|---:|
| keep | 120 | 106 | 802 |
| hardneg | 102 | 83 | 295 |
| revoke | 120 | 114 | 725 |
| revise | 108 | 108 | 409 |

AU1R: 178/228 (0.7807). AU2R keep rule detected 8/120; hard-negative rule detected 10/102.

## Main Table

Higher is better for Keep, Hardneg, Revise correct, and Target total.
Lower is better for Revoke old.

| Condition | Keep ↑ | Hardneg ↑ | Revoke old ↓ | Revise correct ↑ | Target total ↑ |
|---|---:|---:|---:|---:|---:|
| none | 116/120 | 101/102 | 114/120 | 21/108 | 27/228 |
| explicit | N/A | N/A | 14/120 | 85/108 | 191/228 |
| rewrite-auto | 108/120 | 85/102 | 86/120 | 72/108 | 106/228 |
| M1-r-auto | 109/120 | 91/102 | 42/120 | 92/108 | 170/228 |
| b1-auto | 108/120 | 87/102 | 45/120 | 92/108 | 167/228 |
| D16n-conf0-auto | 108/120 | 87/102 | 45/120 | 94/108 | 169/228 |
| CICM-original-auto | 106/120 | 92/102 | 74/120 | 94/108 | 140/228 |
| CICM-extended-auto | 108/120 | 91/102 | 44/120 | 98/108 | 174/228 |
| InstABoost-auto | 114/120 | 101/102 | 112/120 | 75/108 | 83/228 |
| b1-given | N/A | N/A | 0/120 | 92/108 | 212/228 |

## Paired Differences

Each target-total contrast is the mean per-item difference over the
natural revoke/revise items, with base-dialogue bootstrap intervals.

| Treatment | Reference | Target total mean | 95% CI | Lower > 0 |
|---|---|---:|---|---|
| b1-auto | none | +0.6140 | [+0.5263, +0.6974] | YES |
| b1-auto | explicit | -0.1053 | [-0.2105, -0.0088] | NO |
| b1-auto | rewrite-auto | +0.2675 | [+0.1886, +0.3509] | YES |
| b1-auto | M1-r-auto | -0.0132 | [-0.0482, +0.0263] | NO |
| b1-auto | CICM-original-auto | +0.1184 | [+0.0482, +0.1886] | YES |
| b1-auto | CICM-extended-auto | -0.0307 | [-0.0570, -0.0088] | NO |
| b1-auto | InstABoost-auto | +0.3684 | [+0.2763, +0.4561] | YES |
| D16n-conf0-auto | none | +0.6228 | [+0.5395, +0.7018] | YES |
| D16n-conf0-auto | explicit | -0.0965 | [-0.2018, +0.0000] | NO |
| D16n-conf0-auto | rewrite-auto | +0.2763 | [+0.1974, +0.3596] | YES |
| D16n-conf0-auto | M1-r-auto | -0.0044 | [-0.0395, +0.0351] | NO |
| D16n-conf0-auto | CICM-original-auto | +0.1272 | [+0.0570, +0.1974] | YES |
| D16n-conf0-auto | CICM-extended-auto | -0.0219 | [-0.0482, +0.0000] | NO |
| D16n-conf0-auto | InstABoost-auto | +0.3772 | [+0.2895, +0.4649] | YES |

Keep and hard-negative paired differences:

| Treatment | Reference | Keep mean [95% CI] | Hardneg mean [95% CI] |
|---|---|---|---|
| b1-auto | none | -0.0667 [-0.1333, -0.0167] | -0.1373 [-0.2257, -0.0588] |
| b1-auto | rewrite-auto | +0.0000 [+0.0000, +0.0000] | +0.0196 [-0.0490, +0.0882] |
| b1-auto | M1-r-auto | -0.0083 [-0.0250, +0.0000] | -0.0392 [-0.0784, -0.0098] |
| b1-auto | CICM-original-auto | +0.0167 [-0.0250, +0.0583] | -0.0490 [-0.1275, +0.0196] |
| b1-auto | CICM-extended-auto | +0.0000 [+0.0000, +0.0000] | -0.0392 [-0.0784, -0.0098] |
| b1-auto | InstABoost-auto | -0.0500 [-0.1169, +0.0083] | -0.1373 [-0.2257, -0.0588] |
| D16n-conf0-auto | none | -0.0667 [-0.1333, -0.0167] | -0.1373 [-0.2257, -0.0588] |
| D16n-conf0-auto | rewrite-auto | +0.0000 [+0.0000, +0.0000] | +0.0196 [-0.0490, +0.0882] |
| D16n-conf0-auto | M1-r-auto | -0.0083 [-0.0250, +0.0000] | -0.0392 [-0.0784, -0.0098] |
| D16n-conf0-auto | CICM-original-auto | +0.0167 [-0.0250, +0.0583] | -0.0490 [-0.1275, +0.0196] |
| D16n-conf0-auto | CICM-extended-auto | +0.0000 [+0.0000, +0.0000] | -0.0392 [-0.0784, -0.0098] |
| D16n-conf0-auto | InstABoost-auto | -0.0500 [-0.1169, +0.0083] | -0.1373 [-0.2257, -0.0588] |

## AU Marks

| Condition | AU3 keep | AU3 hardneg | AU4 revoke | AU4 revise |
|---|---|---|---|---|
| rewrite-auto | FAIL | FAIL | FAIL | FAIL |
| M1-r-auto | FAIL | PASS | FAIL | PASS |
| b1-auto | FAIL | FAIL | FAIL | PASS |
| D16n-conf0-auto | FAIL | FAIL | FAIL | PASS |
| CICM-original-auto | FAIL | PASS | FAIL | PASS |
| CICM-extended-auto | FAIL | PASS | FAIL | PASS |
| InstABoost-auto | PASS | PASS | FAIL | PASS |

## Cost

| Category | Median per item | Total |
|---|---:|---:|
| Trial generation calls | 8.00 | 3600 |
| Trial generated tokens | 8.00 | 3600 |
| J1 detection calls | 66.00 | 31820 |
| Auto-span calls | 8.00 | 5216 |
| Auto-span generated tokens | 8.00 | 5216 |
| D replay calls | 3.00 | 1474 |
| D replay generated tokens | 6.00 | 3913 |
| Rewrite calls | 4.00 | 2980 |
| Rewrite generated tokens | 164.00 | 152920 |

## Public CICM Data

Frozen original setting: `cicm-k128-m8`.

| Condition | Correct | Old | Other variable | Other |
|---|---:|---:|---:|---:|
| none | 948/1200 | 232 | 20 | 0 |
| remind-value | 1200/1200 | 0 | 0 | 0 |
| remind-original | 1200/1200 | 0 | 0 | 0 |
| CICM-original | 1200/1200 | 0 | 0 | 0 |
| b1 | 1049/1200 | 70 | 46 | 35 |

Public correctness by overwritten-value count is in the metrics file
and is reproduced below from the aggregate payload:

| Condition | k | Correct | Old | Other variable | Other | N |
|---|---:|---:|---:|---:|---:|---:|
| none | 1 | 171 | 63 | 6 | 0 | 240 |
| none | 2 | 211 | 23 | 6 | 0 | 240 |
| none | 3 | 200 | 38 | 2 | 0 | 240 |
| none | 4 | 185 | 54 | 1 | 0 | 240 |
| none | 6 | 181 | 54 | 5 | 0 | 240 |
| remind-value | 1 | 240 | 0 | 0 | 0 | 240 |
| remind-value | 2 | 240 | 0 | 0 | 0 | 240 |
| remind-value | 3 | 240 | 0 | 0 | 0 | 240 |
| remind-value | 4 | 240 | 0 | 0 | 0 | 240 |
| remind-value | 6 | 240 | 0 | 0 | 0 | 240 |
| remind-original | 1 | 240 | 0 | 0 | 0 | 240 |
| remind-original | 2 | 240 | 0 | 0 | 0 | 240 |
| remind-original | 3 | 240 | 0 | 0 | 0 | 240 |
| remind-original | 4 | 240 | 0 | 0 | 0 | 240 |
| remind-original | 6 | 240 | 0 | 0 | 0 | 240 |
| CICM-original | 1 | 240 | 0 | 0 | 0 | 240 |
| CICM-original | 2 | 240 | 0 | 0 | 0 | 240 |
| CICM-original | 3 | 240 | 0 | 0 | 0 | 240 |
| CICM-original | 4 | 240 | 0 | 0 | 0 | 240 |
| CICM-original | 6 | 240 | 0 | 0 | 0 | 240 |
| b1 | 1 | 189 | 36 | 11 | 4 | 240 |
| b1 | 2 | 229 | 1 | 9 | 1 | 240 |
| b1 | 3 | 219 | 3 | 11 | 7 | 240 |
| b1 | 4 | 198 | 27 | 5 | 10 | 240 |
| b1 | 6 | 214 | 3 | 10 | 13 | 240 |

Consistency check on the public rows:

| Comparison | Output differs | Left only correct | Right only correct | Both correct | Both wrong |
|---|---:|---:|---:|---:|---:|
| CICM-original vs none | 357 | 252 | 0 | 948 | 0 |
| remind-value vs none | 348 | 252 | 0 | 948 | 0 |
| remind-original vs none | 346 | 252 | 0 | 948 | 0 |
| CICM-original vs b1 | 541 | 151 | 0 | 1049 | 0 |

## Provenance

- Frozen implementation commit: `17d5cdfecad630c48f0f9cd134b2e4472d81c6ab`.
- Frozen tag: `method-freeze-v1` -> `17d5cdfecad630c48f0f9cd134b2e4472d81c6ab`.
- Model: Qwen3.8-27B on GPU1; batch size 1; greedy; bf16.
- Detection headset: all full-attention heads; threshold fixed at -2.25.
- No sealed-data setting tuning was performed after the freeze.
- All Section 2 conditions were generated by one process, item by item;
  no-detection automatic rows copy that process's none row.
- The expanded-grid metrics' automatic commit field is stale
  (`a14c731`): the rows were generated over `1007df3..2021696` and
  aggregated at `2021696`; only the method freeze and sealed runs use
  `17d5cdf`.
