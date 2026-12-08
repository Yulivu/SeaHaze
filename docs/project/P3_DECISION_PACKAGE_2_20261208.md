# P3 decision package #2

Date: 2026-12-08

## Measurability

dev-v2 has five measurable types: T1, T3, T4, T6, T8. T2 is `0.500` and T5
is `0.000` on Qwen-none keeps. T3/T4/T6 moved from non-measurable in v1 to
measurable in v2.

## Measurable-type results

419 measurable-type items. v2 none/latest/HF rows use v2 histories; unchanged
items reuse identical v1 histories. C rows are from the full-dev v1 run.

| Condition | n | Target (95% CI) |
|---|---:|---:|
| none, v2 | 419 | .523 [.475, .568] |
| ledger, v2 | 419 | .511 [.461, .559] |
| v4-auto, v2 | 419 | .590 [.543, .636] |
| v4-given, v2 | 419 | .747 [.703, .792] |
| ledger+g4, v1 | 419 | .532 [.487, .580] |
| ledger+g16, v1 | 419 | .532 [.487, .580] |
| ledger+v4, v1 | 419 | .592 [.547, .638] |

`v4-pair` was not run because no detector passed the frozen gate.

## Detection

| Detector | Exact recall | Precision | Update-only recall |
|---|---:|---:|---:|
| Pair detector | .0868 | .0682 | .1082 |
| D-1 K=2 | .0778 | — | .2909 |
| D-1 K=4 | .2114 | .0473 | — |
| D-1 K=8 | .3003 | .0318 | — |
| Pair B2 m16/m24 | .0857 | .0793/.0737 | .1071 |
| Pair B2 mutual-best | .0406 | .0694/.0613 | .1037 |

Gemma replacing Qwen in B4 on 30 histories found the same 13 exact pairs:
recall `.0909`, but precision fell from `.0860` to `.0623`.

No detector approaches the gate. More attention candidates improve recall but
precision remains too low.

## Q8 latency accounting

The earlier P2 first-token proxy measured message preparation, prefix-cache
read, prefill, and first-token choice. v4-auto/v4-index apply the intervention
inside that prefill. Ledger construction is not in the answer path and is
cacheable when each user message arrives.

D-1's 25,883 user-message scans and 50,299 J1 scores are not answer-time work:
the profile and candidate decisions can be computed when user messages arrive
and cached. At answer time D-1 adds no new full-history scan. The number 25,883
is not a copy from Q2; it is the sum of P2's two D-1 scan sets.

The measured answer-path ratios remain v4-auto `1.0608` and ledger `1.0186`
relative to none; v4-index was not run.

