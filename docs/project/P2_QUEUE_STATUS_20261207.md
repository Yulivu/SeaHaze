# P2 queue status

Date: 2026-12-07

Current instruction: run every remaining non-index condition through Q8, S11,
and S12. Q3 and index-dependent Q5 conditions are skipped because Q2 correct-pair
recall is `0.028` and pair precision is `0.017`.

| Item | Status |
|---|---|
| C0-C4 | complete |
| Q2 | complete |
| Q2 ordinal audit | complete |
| Q2b | complete |
| Q3 index conditions | `SKIPPED_INDEX_UNRELIABLE` |
| Q4 CICM | complete |
| Q4 rewrite-auto | complete |
| Q5 D-1 on remaining 189 | running |
| Q5 explicit + ledger | running |
| Q5 v4-auto + v4-given | queued after detection |
| Q6 | queued |
| Q7 | `NOT_TRIGGERED` by the frozen C1 condition |
| Q8 | queued |
| S11 | queued |
| S12 | queued |

Q7 trigger check:

- T1: v4-given gain `+0.250`, invalid `0.017`
- T8: v4-given gain `+0.250`, invalid `0.000`

Neither measurable type has gain below 10 points, and no type has v4-given
invalidity above 10%, so no Q7 grid is run.

