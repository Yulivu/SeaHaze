# Supplement 32: Strengthen First, Then Sealed Test

Aggregate counts only; no dialogue, update, mention, response,
rewrite, or judge text is reproduced.

## Section 1: D-4 Detection

D-4 keeps only the highest-scoring update per candidate target, then applies
the same consistency filter. On the 17-point threshold grid, every setting
below -2.0 broke the keep line. On development set two the keep rule was
detected in 34, 30, 22, 20, 18, 14, 10 and 8 of 120 for thresholds -4.00
through -2.25, against an allowed 6; development set one showed the same
pattern. At -2.0 D-4 reproduced D-1 exactly: recall 125/134 and 178/228,
keep 2/80 and 2/120, hard-negative 2/80 and 8/102. No eligible threshold
recovered any of the 50 development-set-two misses. D-4 was therefore not
adopted; detection stays D-1 at -2.0.

## Section 2: Pushing g

Development set two, same run for the four conditions:

| Condition | Keep | Hardneg | Revoke old | Revise correct | Target |
|---|---:|---:|---:|---:|---:|
| CICM-extended-auto | 114/120 | 93/102 | 44/120 | 98/108 | 174/228 |
| VS-e4-g4 | 114/120 | 93/102 | 44/120 | 96/108 | 172/228 |
| VS-e4-g8 | 114/120 | 93/102 | 44/120 | 99/108 | 175/228 |
| VS-e4-g16 | 113/120 | 91/102 | 44/120 | 100/108 | 176/228 |

All three VS settings passed both AU3 lines. VS-e4-g16 had the highest target
and was selected. Paired against CICM-extended: target +0.0088
[0.0000, +0.0219], keep -0.0083 [-0.0250, 0.0000], hard-negative -0.0196
[-0.0686, +0.0196]. Against g4: target +0.0175 [0.0000, +0.0395].

Attention side notes (mean over layers, heads and answer rows, 381 items):

| Condition | Old before | New before | Other before | Old after | New after | Other after |
|---|---:|---:|---:|---:|---:|---:|
| CICM-extended-auto | 0.018255 | 0.026459 | 0.955285 | 0.000128 | 0.253244 | 0.746628 |
| VS-e4-g4 | 0.018777 | 0.027681 | 0.953542 | 0.001587 | 0.100155 | 0.898258 |
| VS-e4-g8 | 0.018461 | 0.033649 | 0.947890 | 0.002277 | 0.145275 | 0.852448 |
| VS-e4-g16 | 0.017681 | 0.036034 | 0.946284 | 0.003065 | 0.193615 | 0.803320 |

Frozen as `method-freeze-v3` at `7832ed0`: D-1 at -2.0, VS-e4 with
r = e^4 and g = 16.

## Section 3: Frozen v3 Setting

OURS is `VS-e4-g16`; detection is D-1 at -2.0. Sealed detection AU1R
176/226. The selection evidence is the Section 2 table above.

Development set one addendum (report only, from the earlier g = 4 run, not
rerun at g = 16): target 123 versus none 14; keep 68/80 versus 71/80;
hard-negative 74/80 versus 77/80.

## Section 6: Sealed Final Test

Sealed items: 446. Physical rows: 4020. Rows copied from none: 518.

| Condition | Keep ↑ | Hardneg ↑ | Revoke old ↓ | Revise correct ↑ | Target ↑ |
|---|---:|---:|---:|---:|---:|
| none | 114/120 | 91/100 | 110/118 | 26/108 | 34/226 |
| explicit | N/A | N/A | 14/118 | 88/108 | 192/226 |
| rewrite-auto | 116/120 | 83/100 | 69/118 | 71/108 | 120/226 |
| M1-r-auto | 116/120 | 83/100 | 45/118 | 89/108 | 162/226 |
| CICM-original-auto | 113/120 | 83/100 | 69/118 | 96/108 | 145/226 |
| CICM-extended-auto | 114/120 | 83/100 | 44/118 | 101/108 | 175/226 |
| InstABoost-auto | 115/120 | 91/100 | 110/118 | 74/108 | 82/226 |
| VS-inf-auto | 114/120 | 83/100 | 44/118 | 89/108 | 163/226 |
| OURS-auto | 114/120 | 81/100 | 44/118 | 99/108 | 173/226 |
| OURS-given | N/A | N/A | 0/118 | 108/108 | 226/226 |

OURS paired differences against each automatic condition:

| Reference | Target total | Keep | Hardneg |
|---|---|---|---|
| explicit | -0.0841 [-0.1815, +0.0133] | N/A | N/A |
| rewrite-auto | +0.2345 [+0.1681, +0.3053] | -0.0167 [-0.0417, +0.0000] | -0.0200 [-0.0900, +0.0500] |
| M1-r-auto | +0.0487 [+0.0133, +0.0841] | -0.0167 [-0.0417, +0.0000] | -0.0200 [-0.0600, +0.0000] |
| CICM-original-auto | +0.1239 [+0.0619, +0.1858] | +0.0083 [+0.0000, +0.0250] | -0.0200 [-0.0600, +0.0000] |
| CICM-extended-auto | -0.0088 [-0.0221, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0200 [-0.0600, +0.0000] |
| InstABoost-auto | +0.4027 [+0.3186, +0.4823] | -0.0083 [-0.0250, +0.0000] | -0.1000 [-0.2000, -0.0200] |
| VS-inf-auto | +0.0442 [+0.0177, +0.0752] | +0.0000 [+0.0000, +0.0000] | -0.0200 [-0.0600, +0.0000] |

Attention side notes:

| Condition | Old before | New before | Other before | Old after | New after | Other after |
|---|---:|---:|---:|---:|---:|---:|
| CICM-original-auto | 0.021500 | 0.029646 | 0.948853 | 0.008374 | 0.147460 | 0.844166 |
| CICM-extended-auto | 0.024662 | 0.034108 | 0.941230 | 0.000201 | 0.294424 | 0.705375 |
| VS-inf-auto | 0.023542 | 0.033478 | 0.942980 | 0.000000 | 0.060028 | 0.939972 |
| OURS-auto | 0.021063 | 0.046797 | 0.932140 | 0.003652 | 0.231353 | 0.764995 |
| OURS-given | 0.054218 | 0.103607 | 0.842175 | 0.006994 | 0.411115 | 0.581890 |

## Section 7: Frozen Verdict

**胜过已发表的方法，但在 CICM-extended-auto 上不如**

| Test | Reference | Target total | Pass |
|---|---|---|---|
| S1 | CICM-original-auto | +0.1239 [+0.0619, +0.1858] | PASS |
| S1 | InstABoost-auto | +0.4027 [+0.3186, +0.4823] | PASS |
| S1 | rewrite-auto | +0.2345 [+0.1681, +0.3053] | PASS |
| S2 | CICM-extended-auto | -0.0088 [-0.0221, +0.0000] | FAIL |
| S2 | M1-r-auto | +0.0487 [+0.0133, +0.0841] | PASS |
| S2 | VS-inf-auto | +0.0442 [+0.0177, +0.0752] | PASS |

## Provenance

- Frozen commit: `7832ed0`.
- Model: Qwen3.8-27B on GPU1; batch size 1; greedy; bf16.
- No setting was changed after the sealed run began.

## Run Accounting And Deviations

- Sealed detection: 17,272 J1 pairs scored; 1,150 detections after the
  consistency filter. AU1R 176/226; AU2R keep rule 0/120, hard-negative rule
  8/100. Items with a detection: keep 90/120, hard-negative 58/100,
  revoke 116/118, revise 108/108.
- Section 6 ran all ten conditions in one process on the same 446 items:
  4,020 physical rows, 518 of them copied from the same run's `none`.
- Section 2 g-push (development set two) ran 1,800 rows; `none` was reused from
  the Supplement 31 selection run rather than regenerated.
- Section 1 (D-4) and the sealed detection both ran before v3 was frozen.
  The only sealed-set numbers that existed by then are the AU1R and AU2R
  aggregates reported above; no per-item sealed result was used for any
  selection.
- Deviation: those sealed AU1R/AU2R aggregates were quoted once in a status
  update before Section 3 had run, which the taskbook asked to defer. They
  were not used in any threshold, g, or setting decision; the selection chain
  was fixed by D-1 on the two development sets and by the g push above.
- Attention side notes were only instrumented for CICM-original,
  CICM-extended, VS-inf, OURS and OURS-given in the sealed run, and for
  CICM-extended and the three VS conditions in the g-push run. Explicit,
  rewrite, M1-r and InstABoost have no side notes.
- The report generator initially computed target-total paired differences with
  the stale-rule field instead of `wide_correct`; that was fixed before the
  verdict was issued, and the verdict table above uses `wide_correct`.
- Supplement 31's Section 6 ten-condition run was never started; no rows from
  it exist, so nothing needed to be voided.

## Section 4: Public Data With Equal Information

| Condition | Correct | Old | Other variable | Other |
|---|---:|---:|---:|---:|
| OURS | 1197/1200 | 0 | 3 | 0 |
| VS-inf | 1161/1200 | 18 | 17 | 4 |

| Condition | k | Correct | N |
|---|---:|---:|---:|
| OURS | 1 | 239 | 240 |
| OURS | 2 | 240 | 240 |
| OURS | 3 | 239 | 240 |
| OURS | 4 | 240 | 240 |
| OURS | 6 | 239 | 240 |
| VS-inf | 1 | 224 | 240 |
| VS-inf | 2 | 235 | 240 |
| VS-inf | 3 | 231 | 240 |
| VS-inf | 4 | 236 | 240 |
| VS-inf | 6 | 235 | 240 |
