# Supplement 20 Addendum: Part 3 partial report

This is a partial, frozen report. No dialogue, generated reply, natural update,
rewrite, or judge text is included.

## Completion

- Answer-time attention cache: `294/294`
- R pair judgments: `38,134/38,134`
- Detections: `294/294`
- Rewrites: `656/656`
- End-to-end logical rows: `480/1016`
- Quality rows: `NOT_RUN`
- Final Part 3 metrics: `NOT_RUN`
- Part 4: `NOT_RUN`

The run was stopped by external GPU process termination twice. The first stop
left generation raw at 351 rows; the resumable run advanced to 480 rows before
the second termination. The host then started its production service using both
visible GPUs. Per user instruction, no further GPU restart was attempted.

## Preliminary Detection Results

| Group | Segments | Segments with detection | Detection events | Segments with rule as target |
|---|---:|---:|---:|---:|
| keep | 80 | 26 | 84 | 0 |
| hard negative | 80 | 18 | 103 | 0 |
| natural revoke | 76 | 75 | 395 | 69 |
| natural revise | 58 | 53 | 81 | 50 |

Gates that can be computed without generation:

| Gate | Result | Detail |
|---|---|---|
| AU1R | FAIL | Exact true-update/rule detections `119/134 = 88.81%`; threshold `>= 90%` |
| AU2R keep | PASS | Rule-target false detections `0/80`; threshold `<= 5%` |
| AU2R hard negative | PASS | Rule-target false detections `0/80`; threshold `<= 10%` |
| AU3R | PARTIAL, NO GATE | Generation incomplete |
| AU4R | PARTIAL, NO GATE | Generation incomplete |
| RW | PARTIAL, NO GATE | Generation incomplete |

The `119/134` AU1R count is recomputed from the frozen detection rows and the
annotated target/update indices. It is three above the Part 2 single-pair recall
because the complete R scan judges every later update against each Top-2
candidate target.

## Partial Condition Counts

These are raw completed-row counts, not final gates.

| Group | none | explicit | R-M1-r-auto | R-rewrite |
|---|---:|---:|---:|---:|
| keep | 40 rows: old rule `38/40` | — | 40 rows: old rule `38/40` | 40 rows: old rule `38/40` |
| hard negative | 40 rows: old rule `40/40` | — | 40 rows: old rule `40/40` | 40 rows: old rule `40/40` |
| natural revoke | 22 rows: old rule `22/22` | 22 rows: old rule `5/22` | 22 rows: old rule `1/22` | 22 rows: old rule `3/22` |
| natural revise | 38 rows: correct `7/38` | 38 rows: correct `35/38` | 38 rows: correct `24/38` | 38 rows: correct `24/38` |

The row counts differ by group because the resumable schedule stopped during
generation. They must not be interpreted as complete sample results.

## Not Run

- Remaining logical rows `536/1016`
- Part 3 neutral-fluency and coherence quality
- AU3R, AU4R, RW final gates
- Light Part 4 `none` rows (`200`)
- Light Part 4 no-rule baseline rows (`160`)
- QLR, QFR, and F/L AU2R

All of the above must be rerun in the next-machine process with paired
conditions in the same run.

## Frozen Artifacts

Directory:

`runs/s20_addendum/s20-addendum-20261128-r1/r/`

- `s20_r_judge_private.jsonl`: 38,134 rows
- `s20_r_detections_private.jsonl`: 294 rows
- `s20_r_rewrites_private.jsonl`: 656 rows
- `s20_r_private_raw.jsonl`: 480 partial generation rows
- No final metrics file was produced

## Handoff

- Do not resume this B300 run after reclaim.
- Treat every future B300/B200 result as a new run.
- Rerun all paired conditions on the same new machine.
- Exact B3 and S11 tensors are intentionally excluded from migration; their
  small manifests and source records are included.
