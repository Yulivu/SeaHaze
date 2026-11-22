# Project Status

Project: ACL SeaHaze: write-time version arbitration in long conversations
Phase: setup-complete-waiting-experiment-approval

## Frozen decisions

- Venue target: ACL 2027 main long paper through ARR.
- First round answers the four questions in the P0b taskbook.
- Stop after each failed stage gate; do not spend compute on later stages.
- Primary model: `Qwen/Qwen3-8B`, thinking disabled.
- Owner-reproduction model: `Qwen/Qwen3-4B`.
- Seed: `20261122`.
- Attention: SDPA unless a later approved run explicitly selects FA2.
- Hyperparameters are not tuned.
- Effective-question threshold: 20.
- Stage A includes the 50-message PIPPA refusal check.
- Stage A and D include report-only 4K/8K/16K context budgets.
- Every code change is committed locally before execution; result notes record
  the commit.

## Current work

Local implementation and synthetic tests are passing. The Pro6000 setup is
complete: code, project environment, datasets, official PatchKV code, and both
Qwen3 models are installed and manifest-verified.

No Stage A-D experiment or model forward run has started. Scheduling policy
selects whichever allowed GPU is free; if only one is free, A -> B -> C -> D
runs serially. Research experiments remain forbidden until separate approval.

## Next allowed action

Wait for explicit experiment approval. Do not run any Stage A-D experiment or
GPU research task before that approval.
