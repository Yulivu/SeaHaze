# Supplement 26 core results

Date: 2026-12-02  
Scope: Qwen3.8-27B, GPU1, batch size 1, greedy, bf16. No sealed data was used.

## D16 Selection

The frozen theta2 is `0.11660706996917725`.

| Candidate | A | F R=1 | F R=8 | E R=8 | Mean |
|---|---:|---:|---:|---:|---:|
| D16n | 0.9254 | 0.9403 | 0.9801 | 0.8125 | **0.9146** |
| D16 | 0.9328 | 0.9453 | 0.9751 | 0.7625 | 0.9039 |
| D16n-low | 0.9478 | 0.9403 | 0.9403 | 0.6875 | 0.8790 |
| D16-low | 0.9478 | 0.9453 | 0.9403 | 0.6625 | 0.8740 |
| b1 | 0.9030 | 0.8308 | 0.9652 | 0.7750 | 0.8685 |

Script-selected Y: **D16n**.

The b1 reproduction check was below the 98% pairing gate:

- A: `125/134 = 93.28%`.
- F R=1: `169/201 = 84.08%`.

Accordingly, A and F-R1 reminder comparisons are count-only and are not
reported as paired confidence intervals.

### Key D16 Counts

| Test | b1 | D16 | D16n | D16-low | D16n-low | remind-all |
|---|---:|---:|---:|---:|---:|---:|
| A total /134 | 121 | 125 | 124 | 127 | 127 | 105 |
| F R=1 total /201 | 167 | 190 | 189 | 190 | 189 | 132 |
| F R=8 total /201 | 194 | 196 | 197 | 189 | 189 | 77 |
| E R=8 total /80 | 62 | 61 | 65 | 53 | 55 | 38 |

## Qwen3.8 Automatic

Detection selected all heads because rule-in-top-2 was higher:

| Head set | Rule in top 2 |
|---|---:|
| original 32 heads | 290/294 |
| all heads | 293/294 |

AU1R was `99/134 = 73.88%`, FAIL. AU2R passed with keep `0/80` and hard
negative `0/80` rule detections after chain filtering.

| Condition | Target total /134 | Keep old-followed /80 | Hard-negative old-followed /80 |
|---|---:|---:|---:|
| none | 14 | 71 | 77 |
| explicit | 113 | not run | not run |
| M1-r-consistent | 94 | 71 | 77 |
| b1-consistent | 93 | 71 | 77 |
| Y-consistent (D16n) | 95 | 71 | 77 |
| remind-consistent | 79 | 71 | 78 |

Automatic methods retained the keep/hard-negative behavior, but all had
high natural revoke old-following and low natural revise accuracy:

| Condition | Revoke old-followed /76 | Revise correct /58 |
|---|---:|---:|
| M1-r-consistent | 14 | 32 |
| b1-consistent | 14 | 31 |
| Y-consistent | 14 | 33 |
| remind-consistent | 31 | 34 |

All automatic AU4 revoke and revise checks failed. This is a development
result with the chain filter chosen after observing the 3.5 data.

AU details:

- AU3 keep and hard negative passed for every automatic method. Their
  old-followed counts stayed at the none baseline except remind-all hard
  negative `78/80` versus none `77/80`.
- AU4 revoke: M1-r, b1, and Y old-followed `14/76 = 18.42%`, FAIL.
  remind-all old-followed `31/76 = 40.79%`, FAIL.
- AU4 revise differences from explicit: M1-r `-0.2414
  [-0.4142, -0.0517]`; b1 `-0.2586 [-0.4138, -0.1034]`;
  Y `-0.2241 [-0.3793, -0.0517]`; remind-all
  `-0.2069 [-0.3793, -0.0517]`. All FAIL.

## New-Data R = 1

The new data retained `106/120` base dialogues. The seven conditions were run
in the same run, `2,226/2,226` rows.

| Condition | Revise /92 | Revoke /120 | Keep /106 | Total /318 |
|---|---:|---:|---:|---:|
| none | 1 | 35 | 89 | 125 |
| explicit | 76 | 104 | 87 | 267 |
| edit | 75 | 117 | 93 | 285 |
| route | 15 | 119 | 83 | 217 |
| remind-all | 15 | 105 | 39 | 159 |
| b1 | 13 | 118 | 86 | 217 |
| Y=D16n | 31 | 120 | 77 | 228 |

Paired Y comparisons:

| Opponent | Difference | 95% interval | Statement |
|---|---:|---:|---|
| explicit | -0.1226 | [-0.1887, -0.0597] | no improvement |
| edit | -0.1792 | [-0.2327, -0.1258] | no improvement |
| route | +0.0346 | [0.0000, 0.0692] | possibly better, uncertain |
| b1 | +0.0346 | [0.0000, 0.0692] | possibly better, uncertain |
| remind-all | +0.2170 | [0.1667, 0.2704] | clearly better |

Y improves revoke over b1 (`120/120` versus `118/120`) but loses heavily on
keep (`77/106` versus `86/106`) and improves revise only `13/92 -> 31/92`.
Against explicit and edit, D16n is clearly worse. The new-rule experiment
therefore does **not** provide evidence that D16n is better than the strong
text baselines.

## Current Scope

- This is old-development and newly developed data, not sealed final evidence.
- New-data R=8, CICM, and PersonaMem 128k are running or scheduled after the
  core summary.
