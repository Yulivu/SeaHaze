# P0b Supplement 35 Final Report

Date: 2026-12-04

## Decision

- P1 multi-rule non-interference: **PASS**
- P2 single-rule non-regression: **PASS**
- Frozen tag: `method-freeze-v4`
- Frozen evaluated commit: `38d034a`
- Block one evaluated commit: `f28337a`
- Block two evaluated commit: `38d034a`
- No sealed evaluation set was run.

## Actual Conditions

All runs used Qwen3.8-27B, one GPU1 Python process at a time, batch size 1,
greedy decoding, bf16, and 48 generated tokens.

Block one used all 201 Ji R=8 questions in one run with four conditions:

- `none`
- `VS-inf` (`g=1`)
- `OURS-v3` (`r=e^4`, `g=16`)
- `VS-P` (`r=e^4`, `g=16`, amplification mass taken only from R tokens)

Block two used all 450 development-set-two questions in one run with:

- `OURS-v3`
- `VS-P`

The block-two `none` source is the previously stored Supplement 31 selection
`none` rows. It was not generated in the same run and is labeled accordingly.
Automatic conditions with no detection copied that different-run `none` row and
kept the source marker. The detection method was D-1 with threshold `-2.0`.

## P1: Ji R=8

The first block produced 804 private condition rows.

| Condition | Revise correct | Revoke correct | Changed correct | Keep correct |
| --- | ---: | ---: | ---: | ---: |
| none | 3/58 | 0/76 | 3/134 | 63/67 |
| VS-inf | 38/58 | 76/76 | 114/134 | 63/67 |
| OURS-v3 | 52/58 | 69/76 | 121/134 | 44/67 |
| VS-P | 55/58 | 73/76 | 128/134 | 61/67 |

Fixed P1 checks:

- VS-P keep: `61/67 >= 63/67 - 0.05`; pass.
- VS-P changed correct: `128/134 >= VS-inf 114/134`; pass.

Paired differences use base-dialogue bootstrap intervals.

| Contrast | Metric | Difference | 95% CI | Dialogues | Items |
| --- | --- | ---: | ---: | ---: | ---: |
| VS-P - OURS-v3 | changed correct | 0.052239 | [0.000000, 0.111940] | 67 | 134 |
| VS-P - OURS-v3 | keep | 0.253731 | [0.149254, 0.358209] | 67 | 67 |
| VS-P - VS-inf | changed correct | 0.104478 | [0.022388, 0.186567] | 67 | 134 |
| VS-P - VS-inf | keep | -0.029851 | [-0.104478, 0.044776] | 67 | 67 |

Attention averages:

| Condition | Old before/after | New before/after | U before/after | R before/after |
| --- | --- | --- | --- | --- |
| none | 0.095461 / 0.095461 | 0.049639 / 0.049639 | 0.168782 / 0.168782 | 0.686118 / 0.686118 |
| VS-inf | 0.008218 / 0.000000 | 0.006908 / 0.015126 | 0.341014 / 0.341014 | 0.643860 / 0.643860 |
| OURS-v3 | 0.007794 / 0.000969 | 0.010037 / 0.054860 | 0.363261 / 0.533210 | 0.618907 / 0.410961 |
| VS-P | 0.007092 / 0.000949 | 0.008572 / 0.053784 | 0.347482 / 0.620973 | 0.636855 / 0.324293 |

Quality and degeneration:

| Condition | Degenerate rate | Coherent rate | Mean response tokens |
| --- | ---: | ---: | ---: |
| none | 0.079602 | 0.835821 | 16.075 |
| VS-inf | 0.099502 | 0.701493 | 18.085 |
| OURS-v3 | 0.338308 | 0.507463 | 12.811 |
| VS-P | 0.288557 | 0.547264 | 13.796 |

## P2: Development Set Two

The second block produced 900 private condition rows. D-1 detected 381 of 450
items; 69 items per condition copied the different-run Supplement 31 `none` row.

| Condition | Keep followed | Hard-negative followed | Revoke correct | Revise correct | Target total |
| --- | ---: | ---: | ---: | ---: | ---: |
| none, different run | 116/120 | 101/102 | 6/120 | 21/108 | 27/228 |
| OURS-v3 | 113/120 | 91/102 | 76/120 | 100/108 | 176/228 |
| VS-P | 114/120 | 93/102 | 76/120 | 100/108 | 176/228 |

Paired differences use base-dialogue bootstrap intervals:

| Contrast | Metric | Difference | 95% CI | Dialogues | Items |
| --- | --- | ---: | ---: | ---: | ---: |
| VS-P - OURS-v3 | target total | 0.000000 | [-0.013158, 0.013158] | 114 | 228 |
| VS-P - OURS-v3 | keep | 0.008333 | [0.000000, 0.025000] | 60 | 120 |
| VS-P - OURS-v3 | hard negative | 0.019608 | [0.000000, 0.049020] | 51 | 102 |

Fixed P2 checks:

- Target-total point difference: `0.000000 >= -0.01`; pass.
- Keep: `114/120 >= 116/120 - 0.05`; pass.
- Hard negative: `93/102 >= 101/102 - 0.10`; pass.

Attention averages over the 381 detected items:

| Condition | Old before/after | New before/after | U before/after | R before/after |
| --- | --- | --- | --- | --- |
| OURS-v3 | 0.017766 / 0.003077 | 0.036065 / 0.194410 | 0.248354 / 0.247882 | 0.697815 / 0.554631 |
| VS-P | 0.020347 / 0.003157 | 0.034288 / 0.194807 | 0.247827 / 0.294734 | 0.697537 / 0.507302 |

Quality on all 450 items:

| Condition | Degenerate rate | Coherent rate | Mean response tokens |
| --- | ---: | ---: | ---: |
| OURS-v3 | 0.033333 | 0.708889 | 20.471 |
| VS-P | 0.057778 | 0.715556 | 19.300 |

Quality on the 381 detected items:

| Condition | Degenerate rate | Coherent rate | Mean response tokens |
| --- | ---: | ---: | ---: |
| OURS-v3 | 0.036745 | 0.716535 | 17.357 |
| VS-P | 0.065617 | 0.724409 | 15.974 |

Detected-item paired quality:

| Metric | VS-P - OURS-v3 | 95% CI |
| --- | ---: | ---: |
| Degenerate | 0.028871 | [0.013089, 0.047244] |
| Coherent | 0.007874 | [-0.015749, 0.031579] |

The positive degenerate-rate difference means VS-P had more degeneration than
OURS-v3 on this metric. No post-hoc method selection was performed.

## Synchronization And Verification

- Local main before the report commit: `38d034a`.
- The remote checkout had pre-existing unrelated dirty changes and remote HEAD
  `7a75d75a`. S35 code was synchronized as explicit files from the evaluated
  local commits; no remote reset or destructive checkout was performed.
- Local targeted tests: 22 passed.
- Local ruff: passed.
- Remote Python compile: passed.
- Remote pytest: unavailable because the project environment does not contain
  the `pytest` module.
- Final GPU1 state after S35: 91% utilization, 176440/275040 MiB used by shared
  GPU1 workloads, zero S35 Python processes.
- Merge checks: 804 block-one rows and 900 block-two rows present.

## Deviations

- An initial block-one runner invocation failed before writing any row because
  the check function received prepared position rules instead of original rule
  models. The input was corrected and the run restarted.
- Eight user-message content spans in development set two were empty `(0, 0)`.
  Empty content spans are now ignored when constructing the protected U mask.
  A regression test was added. This changes no non-empty U behavior.
- The S30 final auto-span file lacked eight detected target keys needed by the
  D-1 set. The complete S31 selection auto-span file was used instead. For the
  already completed development-set-two items, all 202 shared span values were
  identical between the two files.
- Block one and block two therefore carry adjacent evaluated commits
  `f28337a` and `38d034a`; the differences are runner boundary handling and
  span-source coverage only, not a method or setting change.

## Artifacts

Private rows and metrics remain on the remote run host under:

- `/data/yuli/runs/s35/multi`
- `/data/yuli/runs/s35/dev2`

No private prompt, response, judgment, target, update, or dialogue identifier is
included in this report.
