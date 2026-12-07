# P2 final summary

Date: 2026-12-08

All requested non-index queue items are complete. Q3 and every index-dependent
Q5 condition remain `SKIPPED_INDEX_UNRELIABLE` under the user's instruction.

Code versions:

- Q4 CICM `833ff8c`; rewrite `a47a312`
- Q5 `c767d6a`
- Q6 `802112a`
- Q7 `e19678d`
- Q8 `55d231a`
- S11 `e19678d`
- S12 `55d231a`

Key results:

| Block | Condition | n | Target | Note |
|---|---|---:|---:|---|
| Q4 | none | 300 | 0.4167 | same run |
| Q4 | rewrite-auto | 300 | 0.4167 | 0.0000 [-0.0449, 0.0488] vs none |
| Q4 | CICM-original | 300 | 0.4300 | +0.0133 [-0.0275, 0.0543] vs none |
| Q4 | CICM-extended | 300 | 0.4300 | +0.0133 [-0.0400, 0.0695] vs none |
| Q5 | none | 489 | 0.4519 | S5 reference |
| Q5 | explicit | 489 | 0.4765 | +0.0245 [-0.0041, 0.0549] vs none |
| Q5 | ledger | 489 | 0.4969 | +0.0450 [0.0126, 0.0776] vs none |
| Q5 | v4-auto | 489 | 0.5256 | +0.0736 [0.0278, 0.1185] vs none |
| Q5 | v4-given | 489 | 0.6299 | +0.1779 [0.1387, 0.2200] vs none |
| S12 | none | 300 | 0.4167 | same run |
| S12 | V-Steer-given | 300 | 0.5100 | +0.0933 [0.0596, 0.1304] vs none |
| S12 | v4-given | 300 | 0.5667 | V-Steer is -0.0567 [-0.0836, -0.0289] |

Other completed checks:

- Q2 update-index audit: numbering is consistent; update-only pair recall is
  0.160 and item recall 0.396, versus strict-pair recall 0.028.
- Q6: 190/371 generated after up to 10 attempts; dialogue-grouped Qwen embedding
  authenticity AUC `0.9975`. The F2 gate (`AUC <= 0.90`) was not met.
- Q7: `NOT_TRIGGERED`; T1 and T8 each gained 25 points from v4-given and no type
  exceeded 10% invalidity.
- Q8: median first-token ratio to none is `1.0608` for v4-auto and `1.0186` for
  ledger. Shared D-1 used 25,883 user-message scans and 50,299 J1 scores.
- S11: r=e2/g=16 target `0.5132`; r=e4/g=1 `0.5000`; r=e4/g=4 `0.5066`;
  r=e4/g=16 `0.5066`; unprotected `0.5000`; r=inf/g=16 `0.0921` with 82.89%
  invalid replies.

Merge and synchronization:

- Q4 aggregate and all non-index Q5 conditions were merged by item and
  condition; no condition missing within its intended subset.
- Public aggregate JSON files were copied under `runs/p1/diagnostics/`; private
  rows remain on the run host and were not copied into reports.
- The stale untracked `tests/test_s12_b.py` still fails two pre-existing tests;
  all other tests pass. It was not modified.

Deviations:

- Q5 vLLM initially failed under the wrong Python environment and then under a
  cache-size limit; the final run used the project vLLM environment,
  `max_model_len=32768`, and `max_num_seqs=64`.
- Q4 rewrite retained original update text for 88/1,539 rewrite failures.
- Q6's three-attempt run retained 189 items and was preserved but excluded; the
  10-attempt run is authoritative.
- Q5 `none`/`latest` are S5 runs and are not same-run pairs with added Q5 rows.
- S12 maps the old-value token span rather than the whole rule message; all 147
  applicable spans resolved, and positive DLA query heads were unioned to 64 KV
  heads across 16 full-attention layers.
- Q8 v4-index latency and all index-derived Q5 conditions were not run.

