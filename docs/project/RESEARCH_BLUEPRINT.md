# Research Blueprint

## Problem anchor

Append-only long histories contain multiple incompatible versions of the same
state. Full-context reading requires the model to resolve the conflict at
inference time and therefore leaves stale-state failures.

## Method thesis

At each write, place the accumulated old state in an MLP patch and only the new
session in context. Fit a low-cost incremental patch by matching the behavior
of that recursive teacher with a no-history student. Use directional forgetting
so repeatedly touched state directions are overwritable while unrelated old
experience is retained.

## Estimator

For layer keys `H` and residual targets `E = teacher_output - student_output`:

```text
delta_W.T = (H.T H + R_tilde + lambda I)^-1 H.T E
R <- R + H.T H
R_tilde = R - (1 - mu) R V (V.T R V)^+ V.T R
```

`V` is the leading right-singular subspace of `H` containing at least 99% of
its squared singular energy.

## Sequential gates

1. A: full-context stale rate on effective questions.
2. B: official owner reproduction, implementation consistency, and patch
   memory transfer.
3. C: old state in patch plus new state in context must reduce stale bias and
   retain old conversational content.
4. D: recursive directional forgetting must satisfy paired stale-rate and
   recall gates against controls.

No later stage is run after a failed prior gate.

## Measurement anchors

- Candidate score margin: `S(current) - S(stale)`.
- Stale bias: `margin <= 0`.
- Recall: token-summed method improvement divided by token-summed full-context
  improvement.
- Intervals: 1,000 question-level bootstrap resamples with paired differences.
- General behavior: held-out role-play reply recovery and full-vocabulary KL
  recovery when PIPPA is available.
