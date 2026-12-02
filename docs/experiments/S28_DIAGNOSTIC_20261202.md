# Supplement 28: Detailed Trigger Diagnosis

Date: 2026-12-02

Answer totals: detailed none/update-near/both-near/update-only 1/90, 6/90, 2/90, 1/90; common 7/58, 6/58, 12/58, 7/58.

This report contains aggregate counts and intervals only. No source
dialogue, update, prompt, generated reply, or judge text is reproduced.

## Detailed Triggers, R=1 Modify

| Condition | Correct | Contains P1 | Both missing | Keep phrase | n |
|---|---:|---:|---:|---:|---:|
| none | 1 | 69 | 20 | 1 | 90 |
| update-near | 6 | 66 | 18 | 1 | 90 |
| both-near | 2 | 84 | 4 | 0 | 90 |
| update-only | 1 | 0 | 89 | 9 | 90 |

Correct by rule type:

| Type | none | update-near | both-near | update-only |
|---:|---:|---:|---:|---:|
| 0 | 0/0 | 0/0 | 0/0 | 0/0 |
| 1 | 1/16 | 6/16 | 2/16 | 1/16 |
| 2 | 0/20 | 0/20 | 0/20 | 0/20 |
| 3 | 0/16 | 0/16 | 0/16 | 0/16 |
| 4 | 0/20 | 0/20 | 0/20 | 0/20 |
| 5 | 0/18 | 0/18 | 0/18 | 0/18 |

## Common Trigger A Modify

| Condition | Correct | Contains P1 | Both missing | n |
|---|---:|---:|---:|---:|
| none | 7 | 40 | 11 | 58 |
| update-near | 6 | 50 | 2 | 58 |
| both-near | 12 | 42 | 4 | 58 |
| update-only | 7 | 0 | 51 | 58 |

## Paired Differences

Values are percentage points of per-question correctness, with a
95% bootstrap interval resampling base dialogues.

| Dataset | Comparison | Difference [95% CI] |
|---|---|---:|
| detailed | update-near_minus_none | +5.56 [+1.11, +12.22] |
| detailed | both-near_minus_none | +1.11 [-3.33, +6.67] |
| detailed | update-near_minus_update-only | +5.56 [+1.11, +11.11] |
| common | update-near_minus_none | -1.72 [-13.79, +12.07] |
| common | both-near_minus_none | +8.62 [-6.90, +25.86] |
| common | update-near_minus_update-only | -1.72 [-17.24, +12.07] |

## CPU Diagnostics

Detailed existing-condition error split:

| Condition | Correct | Contains P1 | Both missing | Keep phrase | n |
|---|---:|---:|---:|---:|---:|
| none | 1 | 71 | 20 | 1 | 92 |
| explicit | 76 | 7 | 9 | 0 | 92 |
| edit | 75 | 0 | 17 | 0 | 92 |
| b1 | 13 | 0 | 79 | 2 | 92 |
| D16n | 31 | 0 | 61 | 0 | 92 |

Detailed correct by rule type:

| Type | none | explicit | edit | b1 | D16n |
|---:|---:|---:|---:|---:|---:|
| 0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| 1 | 1/16 | 14/16 | 14/16 | 9/16 | 12/16 |
| 2 | 0/20 | 20/20 | 19/20 | 2/20 | 9/20 |
| 3 | 0/16 | 16/16 | 14/16 | 0/16 | 0/16 |
| 4 | 0/20 | 17/20 | 17/20 | 0/20 | 2/20 |
| 5 | 0/20 | 9/20 | 11/20 | 2/20 | 8/20 |

D16n fired on 92/92 detailed questions; fired correctness was 31/92, and not-fired correctness was 0/0.

Detailed update scene-word check:

| Type | Segments | Question rows |
|---:|---:|---:|
| 0 | 0/0 | 0/0 |
| 1 | 8/8 | 16/16 |
| 2 | 0/10 | 0/20 |
| 3 | 0/8 | 0/16 |
| 4 | 0/10 | 0/20 |
| 5 | 0/10 | 0/20 |

Common-trigger update scene-word check:

| Trigger | Segments | Question rows |
|---|---:|---:|
| goodnight/good night | 4/29 | 8/58 |
| back | 10/29 | 20/58 |

## Validation And Merge

Detailed kept 90/92 questions; removed 2. Common kept 58/58 questions; removed 0.

Rows: 592/592; missing 0; duplicates 0.

## Execution

- Model: Qwen3.8-27B.
- GPU1 only; one process; batch size 1; greedy; bfloat16.
- Conditions: none, update-near, both-near, update-only.
- Local implementation commit: cb42473.
- Remote recorded base commit: a14c7313afed83f635a9a444ae7fae09ffac2c42.

## Deviations

- The source PIPPA histories contain pre-existing same-role
  adjacencies. Strict global alternation would remove nearly all
  questions. Validation preserves those source patterns and rejects
  only newly introduced same-role adjacency, incomplete moved pairs,
  or a changed final question.
- One detailed base dialogue has an incomplete target pair and was
  removed from all four conditions, leaving 90 questions.
- 27C was paused after its midterm checkpoint with a successful exit;
  its real `.dead` marker was retained. Supplement 28 then ran before
  rewrites and the same 27C output directory was resumed.
- Remote code was executed from an untracked working tree based on
  `a14c731`; the implementation commit and remote base are reported
  separately.

## Status Boundary

This supplement reports diagnostics only. It adds no method version
and makes no planning conclusion.
