# Experiment Plan

## Launch order

1. Build the project environment and fetch pinned code.
2. Download selected datasets and models into project staging.
3. Verify manifests, then publish approved raw dataset revisions.
4. Run model-independent tests and one-GPU smoke.
5. GPU0: Stage A. GPU1: B1/B2.
6. GPU0/1: B3 and Stage C by question.
7. GPU0/1: six Stage D settings, split by setting.

## Formal run inputs

- Main model: `Qwen/Qwen3-8B`
- Owner model: `Qwen/Qwen3-4B`
- Seed: `20261122`
- Attention: SDPA
- Lambda0: `0.001`
- Allowed GPUs: GPU0 and GPU1 only
- Threads: at most 24 per process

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
