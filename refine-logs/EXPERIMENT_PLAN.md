# Experiment Plan

## Code and provenance rule

- Commit every code change locally; do not push unless explicitly requested.
- Every stage result note must contain the commit hash from
  `git rev-parse HEAD`; a dirty worktree blocks formal evidence.
- Baseline setup commit: `538e772b450801b7bf87fcdabaabe14906a0aa34`.
- Supplementary pre-run rules commit: resolve with `git rev-parse HEAD` after
  the supplementary commit.

## Launch order

1. Build the project environment and fetch pinned code.
2. Download selected datasets and models into project staging.
3. Verify manifests, then publish approved raw dataset revisions.
4. Run model-independent tests and an infrastructure smoke.
5. Choose whichever of GPU0/GPU1 has no heavy process. Never preempt or use
   GPU2/GPU3.
6. If only one allowed GPU is free, run A -> B -> C -> D serially.
7. If a second allowed GPU becomes free, run A on the first free GPU and
   B1/B2 on the second; never require a specific physical GPU when another
   allowed GPU is free.

## Formal run inputs

- Main model: `Qwen/Qwen3-8B`
- Owner model: `Qwen/Qwen3-4B`
- Seed: `20261122`
- Attention: SDPA
- Lambda0: `0.001`
- Allowed GPUs: GPU0 and GPU1 only
- Threads: at most 24 per process
- Effective-question threshold: 20 for Stage A and the 11.4 source exclusion
  rule. The stale-rate thresholds remain `>= 0.15` and interval lower bound
  `>= 0.08`.

## Stage A preflight

Before any Stage A forward scoring:

1. Select 50 PIPPA user messages from records outside the PIPPA sample used
   for the state questions.
2. Generate replies with the main model at temperature 1.0 for at most 64
   tokens.
3. Record refusal count and rate. A rate `>= 0.05` switches the entire run to
   `meta-llama/Llama-3.1-8B-Instruct`; if the fallback is unavailable, stop
   before Stage A and report.

## Context budget ladder

Stage A scores the original `none`, `old`, `new`, and `full` inputs, plus
`full_4k`, `full_8k`, and `full_16k` report-only truncations. Truncation drops
oldest history first and always retains the persona and question. Only the
original full-context result participates in the A decision.

Stage D adds `full_context_4k`, `full_context_8k`, and `full_context_16k`
beside the original `full_context` control. Each budget is measured on both
state and old-event recall, but only the original full-context result is used
in D-1.

## Gate execution

After each stage, run:

```bash
python scripts/decide_from_csv.py <run-dir> --stage <a|b|c|d> --require-pass
```

Exit code `2` means no source passed the stage gate. Stop and report; do not
start the next stage.

## Stage outputs

- Stage A: `stage_a_scores.csv`, `stage_a_summary.json`
- Stage B: `stage_b_scores.csv`, `stage_b_summary.json`, official reproduction
  report
- Stage C: `stage_c_status.csv`, `stage_c_recall.csv`,
  `stage_c_summary.json`
- Stage D: `stage_d_status.csv`, `stage_d_recall.csv`,
  `stage_d_summary.json`
- Combined: `question_summary.csv`, `decisions.json`

## Shrinkage order

Only after measuring smoke write time:

1. Drop Stage D PIPPA.
2. Reduce knowledge-update questions from 40 to 32.
3. Reduce old-event recall probes from five to three per session.

Every applied shrinkage is recorded in the run metadata.
