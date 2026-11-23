# Project Status

Project: ACL SeaHaze: write-time version arbitration in long conversations
Phase: batch1-code-ready-waiting-launch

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
- The 2026-11-23 supplement removes the 4K/8K/16K context ladder; full context
  stays capped at 24K tokens.
- Every code change is committed locally before execution; result notes record
  the commit.
- The 2026-11-23 supplement makes recursive no-prior residual writing the main
  method and adds ritual-rule validity as the first-priority Stage D source.
- The latest 2026-11-23 supplement limits this round to Batch 1: rituals,
  PIPPA state, knowledge update, B2/B3/C, and 18 ritual D items only.

## Current work

Local implementation and synthetic tests are passing. The Pro6000 setup is
complete: code, project environment, datasets, official PatchKV code, and both
Qwen3 models are installed and manifest-verified.

No Stage A-D experiment or model forward run has started. Batch-1 code and
preflight self-checks are complete. Scheduling policy selects an allowed GPU
with sufficient shared memory; if only one has headroom, A -> B -> C -> D runs
serially. The user has not yet authorized the launch after this latest
revision.

## Next allowed action

Wait for explicit experiment approval. Do not run any Stage A-D experiment or
GPU research task before that approval.
