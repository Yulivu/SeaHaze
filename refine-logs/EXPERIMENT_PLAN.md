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
5. Choose an allowed GPU0/1 with at least 24 GB free memory; sharing is
   permitted.
6. If only one allowed GPU has headroom, run A -> B -> C -> D serially.
7. If both have headroom, run A on one and Batch-1 B2/SQuAD checks on the
   other.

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

## Stage D settings

Batch 1 runs:

1. cumulative statistics;
3. no-prior residual writing: **main method**;
6. independent per-session patches summed afterward.

Batch 2 reserves hard null-space protection and global forgetting with
`mu=0.5`. Global forgetting with `mu=0.9` is not run at all. Directional
forgetting is retained only for the equivalence self-check.

## Ritual-rule source

The 2026-11-23 supplement adds `ritual_rules` as the first-priority source:

- two ritual types (`goodnight`, `return`);
- three arrangements (`hold`, `modify`, `withdraw`);
- 60 PIPPA conversations, ten in each type-by-arrangement cell;
- four token-balanced sessions before evaluation;
- OOC rule insertion in sessions 1 and, when applicable, 3;
- fixed ideal and append-only system-prompt controls.

Stage A uses first-session rule visibility as the effective-question condition
and reports error rates by arrangement and in total. Stage B3 uses hold only.
Stage C uses modify and withdraw. Batch-1 Stage D uses 18 ritual conversations,
three from each cell. Batch 2 reserves knowledge updates and PIPPA state.

## Batch split

Only Batch 1 is authorized in this round:

- A: ritual rules (60), PIPPA state (maximum 100), knowledge update with
  oracle and short-distractor histories, refusal check; no MAB.
- B: B2 equivalence and 20 SQuAD no-cache checks; no B1 owner reproduction.
- C: sources entering from A's headroom or gray-zone rule.
- D: ritual rules only, 18 conversations, settings 1/3/6, controls full
  context, last session, fixed ideal, fixed append.

Batch 2 remains blocked:

- owner reproduction B1;
- MAB A-C;
- D knowledge update (16) and PIPPA state (8);
- D settings 2/4 and recursive-summary/BM25 controls.

## Stage D comparison scope

- Batch 1 ritual rules: 18 conversations, three per cell, settings 1/3/6.
- Batch 2 is not part of this run.

The Batch 1 D gate is:

- `D-R`: no-prior rule error rate minus full-context rule error rate has a
  paired interval upper bound below zero.

D-1/D-2 are reserved for Batch 2.

## Gray-zone transition

A source with effective questions `>= 20` and stale/rule error rate in
`[0.10, 0.15)` is a gray-zone source and enters B3/C with the gray label.
Headroom uses the original `>= 0.15` and interval-low `>= 0.08` rule. If all
sources are below `0.10`, stop.

## Stage A preflight

Before any Stage A forward scoring:

1. Select 50 PIPPA user messages from records outside the PIPPA sample used
   for the state questions.
2. Generate replies with the main model at temperature 1.0 for at most 64
   tokens.
3. Record refusal count and rate. A rate `>= 0.05` switches the entire run to
   `meta-llama/Llama-3.1-8B-Instruct`; if the fallback is unavailable, stop
   before Stage A and report.

## Context budget

The added 2026-11-23 taskbook supersedes the earlier 4K/8K/16K ladder. Use
only the original P0b full-context setting: at most 24K tokens, no YaRN, and
no longer-context extensions in this round.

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

1. Reduce Batch-1 ritual D from 18 to 12 conversations.
2. Reduce old-event recall probes from five to three per session.

Every applied shrinkage is recorded in the run metadata.
