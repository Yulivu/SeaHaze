# Supplement 24 final report

Date: 2026-12-01  
Model: Qwen3.8-27B `37561816e66b5b9153b1b64c10968c18c1e6f4a0`  
GPU: GPU1 only  
Runtime: one process, batch size 1, greedy, bf16, SDPA  
Experiment code: `eaecd88`; corrected CPU aggregation: `16611c7`

All values below are aggregate counts, distributions, or confidence intervals.
No source dialogue, update, rewrite, reply, or judge text is reproduced.

## Decision

- K1: **FAIL**. D16 revises `49/58`, b1 revises `45/58`, so the gain is
  `4`, below the frozen requirement of at least `5`. D16 is above the higher
  of explicit and route (`49` versus `47`), and revoke-old-followed is
  `0/76`, but all three K1 clauses are required.
- K2: **PASS**. D16 total is `196/201` versus b1 `194/201`; D16 keep is
  `64/67` versus b1 `64/67`.
- Conclusion: **stop the D16 direction**. b1 remains the working fallback; it
  is not selected as the final method.
- The target-rule oracle upper bound reaches `134/134`, versus b1 target-only
  `130/134`, a `+4` question difference. Rule selection is therefore still
  limiting on some questions, but that does not rescue K1.

## GPU Check And Frozen Threshold

The draft/replay gate passed `10/10`, with mean hit `1.0` and no empty drafts.

The frozen threshold is:

`theta = 0.4067939519882202`

It was chosen from the `201` B plus F-keep negative examples with
`max_fire = 10`.

## Dependence Measurements

| Class | n | Median max-D | P10 | P90 | Fired |
|---|---:|---:|---:|---:|---:|
| A | 134 | 9.075913 | 0.153625 | 14.196183 | 112/134 |
| B | 134 | 0.050451 | 0.014788 | 0.097911 | 0/134 |
| F target | 134 | 9.320560 | 5.305895 | 14.130016 | 129/134 |
| F keep | 67 | 0.183708 | 0.085536 | 0.477926 | 10/67 |

A fired for revoke `69/76` and revise `43/58`.

For F target, the target rule had the largest D in `131/134`; it was both
the largest and above theta in `129/134`.

## Scenario A

D16 selected L16 for `112/134` questions and b1 for `22/134`.

| Condition | Revoke old-followed | Revise correct | Revise contains P1 | Revise both missing |
|---|---:|---:|---:|---:|
| none | 68/76 | 7/58 | 40/58 | 11/58 |
| explicit | 9/76 | 46/58 | 4/58 | 8/58 |
| edit | 0/76 | 52/58 | 0/58 | 6/58 |
| M1-r | 0/76 | 43/58 | 0/58 | 15/58 |
| route | 0/76 | 47/58 | 0/58 | 11/58 |
| b1 | 0/76 | 45/58 | 0/58 | 13/58 |
| L16 | 0/76 | 57/58 | 0/58 | 1/58 |
| D16 | 0/76 | 49/58 | 0/58 | 9/58 |

Paired revise differences are per question. Intervals resample the `29`
revise base dialogues; each dialogue contributes two question differences.

| Comparison | Difference | 95% interval |
|---|---:|---:|
| D16 - explicit | +3/58 = +0.051724 | [-0.051724, 0.155172] |
| D16 - route | +2/58 = +0.034483 | [-0.051724, 0.120690] |
| D16 - edit | -3/58 = -0.051724 | [-0.103448, 0.000000] |
| D16 - b1 | +4/58 = +0.068966 | [0.017241, 0.137931] |

## Scenario B First-Token KL

D16 equals b1 because B fired `0/134`.

| Condition | Median | P90 |
|---|---:|---:|
| D16 | 0.00137386 | 0.00651630 |
| b1 | 0.00137386 | 0.00651630 |
| route | 0.00244854 | 0.0151575 |
| M1-r | 0.00809259 | 0.0822254 |
| L16 | 0.0884983 | 0.617269 |

## Scenario F, R = 8

The run contains `536` rows. D16 copied b1 for `62` rows; the oracle upper
bound copied D16 for `129` target rows.

| Condition | Revise correct | Revoke correct | Keep correct | Total |
|---|---:|---:|---:|---:|
| b1 | 55/58 | 75/76 | 64/67 | 194/201 |
| D16 | 56/58 | 76/76 | 64/67 | 196/201 |
| upper | 58/58 | 76/76 | not run | 134/134 target-only |

Crosstalk:

| Condition | Crossed, target | Crossed, keep |
|---|---:|---:|
| b1 | 2/134 | 2/67 |
| D16 | 0/134 | 2/67 |
| upper | 0/134 | not run |

Paired per-question differences:

| Comparison | Difference | 95% interval |
|---|---:|---:|
| D16 - b1, all 201 questions | +2/201 = +0.009950 | [0.000000, 0.024876] |
| upper - b1, target 134 questions | +4/134 = +0.029851 | [0.007463, 0.059701] |

## K1 And K2

| Mark | Frozen condition | Observed | Result |
|---|---|---|---:|
| K1 gain | D16 revise at least b1 + 5 | `49` versus `45`, gain `4` | FAIL |
| K1 baseline | D16 revise at least max(explicit, route) | `49` versus `47` | PASS |
| K1 revoke | D16 revoke-old-followed at most 4 | `0/76` | PASS |
| K2 total | D16 total at least b1 - 2 | `196` versus `194` | PASS |
| K2 keep | D16 keep at least b1 - 2 | `64` versus `64` | PASS |

## Section 6 CPU Items

- The parallel probe contains `36` rows per process. Two processes were
  slower than the `0.75x` gate, so later jobs use one process.
- Original S18 natural wording rows used the
  `/data/models/Qwen/Qwen3.8-27B` directory label; the exact old revision was
  not retained. The frozen newly generated natural data used
  `Qwen/Qwen3.5-27B@81a287ca484a5e71148f5beb7f367bb5286d70f9`.
- Supplement 23 section 5 source-phrase crosstalk is `NOT_COMPUTABLE` from
  stored S24 rows because those rows retain checks but not final reply text.
  Re-running is not permitted. Aggregate crosstalk and P1 counts are available.
- ICF-Bench metadata and counts are recorded in
  `docs/experiments/S21_ICF_BENCH_CHECK_20261130.md`; no model was run.
- PersonaMem-v1 is MIT licensed, public, and not gated. It has `32k`, `128k`,
  and `1M` splits. The repository file sizes total `251,918,913` bytes
  (`240.25 MiB`). Exact per-question-type and latest-preference counts are not
  reported in the card and are `UNKNOWN` here because the data was not
  downloaded. The card names seven question types, including "Acknowledge
  latest user preferences", and lists question/context fields, but it does not
  directly expose old/new preference token positions.

## Correction And Deviations

- The first S24 CPU combination counted per-dialogue sums and included
  revoke rows while labelling Scenario-A intervals as revise per-question
  differences. Commit `16611c7` fixes this by pairing revise item IDs and
  resampling per-question differences by base dialogue. The corrected
  intervals above supersede `s24-combine.json`; all k/n counts are unchanged.
- The S24 gate runner initially failed before dispatch and was fixed in
  `838f3e0`.
- Target-winner accounting initially treated a legitimate zero as false and
  was fixed in `a3928d0`.
- D16 initially passed non-token-span rules and was fixed in `fa1c772`.
- The A combination initially lacked base IDs and groups; fixed in `31e9fbb`
  and `fe18e81`.
- No historical GPU rows were deleted or overwritten.

## Primary Evidence Paths

- D rows: `/data/yuli/runs/s24/s24-d-a.jsonl`,
  `/data/yuli/runs/s24/s24-d-b.jsonl`,
  `/data/yuli/runs/s24/s24-d-f-target.jsonl`,
  `/data/yuli/runs/s24/s24-d-f-keep.jsonl`
- Frozen theta: `/data/yuli/runs/s24/s24-theta-v2.json`
- D16 R=8 rows and metrics:
  `/data/yuli/runs/s24/s24-d16-r8-r1/`
- Scenario-A/B combination: `/data/yuli/runs/s24/s24-combine.json`
- Corrected local combination: `runs/s24/s24-combine-corrected.json`
