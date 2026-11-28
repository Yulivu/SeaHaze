# ACL SeaHaze migration handoff (2026-11-28)

## Scope

- Source project data: `/data/yuli/projects/ACL_SeaHaze`
- Source code: `/data/yuli/code/ACL_SeaHaze`
- Local code: `/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`
- Local migration target: `/Users/yuli/Desktop/Research/migrations/ACL_SeaHaze_20261128`
- AutoDL target: pending user-provided connection information
- Reclaim deadline: `2026-11-28 19:00 Asia/Shanghai`

This migration moves all non-tensor evidence, code, environment/source records,
and the small non-excluded `.pt` files. It does not move model weights, raw
datasets, virtual environments, vLLM caches, B3 PatchKV tensors, or S11
full-vocabulary tensors.

## Stage Status

- Supplement 20 original: complete. AU1 fail `54/134`; AU2 pass; AU3 pass;
  AU4 fail; AU5 pass; QL pass; QF fail `9/40`.
- Addendum Part 1 CPU funnel: complete. The original `54/134` detection count
  is decomposed in `docs/experiments/S20_ADDENDUM_PART1_20261128.md`.
- Addendum Part 2 probes: complete. Selected `SCORE*=sum`, `K*=2`,
  `JUDGE*=J1`. Rule Top-2 `291/294`; J1 natural recall `116/134`; keep and
  hard-negative false segments both `0/80`.
- Addendum Part 3: frozen partial. R judges and detections are complete;
  rewrites are complete; end-to-end generation reached `480/1016`; quality and
  final gates were not produced. See
  `docs/experiments/S20_ADDENDUM_PART3_PARTIAL_20261128.md`.
- Addendum Part 4: `NOT_RUN`. The approved light implementation exists, but the
  host production service took both GPUs and the user directed final wrap-up.
- Part 4 R-M1-r-auto, QLR, QFR, and F/L AU2R are `NOT_RUN` and must be rerun on
  the next machine with `none` in the same process.

## Current Processes

No project GPU process remains. B300 external process control terminated the
Part 3 workers twice; the host production service subsequently took both GPUs.
Per user instruction, no further restart was attempted.

## Git State

At receipt of reply 2:

- Old B300 HEAD was `f64fcd8`.
- Local HEAD was `545863f`.
- `f64fcd8` is the merge base.
- Local was exactly one documentation commit ahead: `545863f`.
- There was no divergence, merge, or rebase.

Subsequent commits were synced through a git bundle. The current main heads are
recorded in the final closing report. A B300-only migration branch and an
`--all` bundle will be created after the active work is frozen.

## Exact Tensor Exclusion

Do not copy:

- `runs/stage_b/b300-b3-rules-recompute-20261124-r1/patch_cache/*.pt`
  - 72 files, `486.00 GiB`
  - 55 demonstration, 17 default
  - Rebuild from pinned Qwen3-8B, saved references, and code if ever needed
- `runs/s11/**/full_vocab_rows/*.pt`
  - about `17.8 GiB`
  - Historical stopped scoring route; rerun only if explicitly needed

Copy the small B3 results and references:

- `reference_cache/*.jsonl`
- `stage_b_rules_b3.csv`
- `stage_b_summary.json`
- `RESULT_NOTE.md`
- `artifacts/migration_20261128/b3_patch_manifest.tsv`

The patch manifest records every omitted patch's filename, byte count, base
dialogue, reference set, model revision, seed, attention implementation, run
commit, and PatchKV configuration. No SHA-256 was computed for patch tensors.

## Other `.pt` Files

Six `.pt` files outside the two excluded tensor sets total `28,167,918` bytes,
which is below 5 GiB. All six are approved for migration:

- Five `runs/s11/m-u-diagnostic-r1/point-*.pt` files
- `e0/runs/s12_c_20261126_r1/directions.pt`

## Environment Records

Located under
`/data/yuli/projects/ACL_SeaHaze/artifacts/migration_20261128/`:

- Python versions and complete pip freezes for `acl-seahaze` and `vllm`
- Full `nvidia-smi` output
- Torch, CUDA, Transformers, vLLM, FLA, and causal-conv1d versions
- Pinned model and PIPPA source/revision/file manifests
- Verified small config/tokenizer/template hashes
- PIPPA full-file SHA-256 values
- Recorded non-secret environment variables
- Watchdog and supervisor record

Model weight shard hashes are taken from the existing frozen
`snapshot_manifest.json`; they were not recomputed while GPU work was active.

## Target Layout

On both targets, use:

```text
ACL_SeaHaze_20261128/
|-- project-data/       # all approved project data and non-excluded .pt files
|-- code/               # code working tree, excluding venv/cache
|-- code.bundle         # git bundle --all
|-- code-tree.tar.xz    # full code directory minus venv/cache
|-- project-data.tar.xz # approved project data minus excluded tensors
|-- manifests/          # sha256 list and transfer accounting
`-- HANDOFF.md
```

The Mac direct pull measured only about `23.7 KiB/s` for an incompressible
16 MiB test. Use compressed archives and prefer a direct B300-to-AutoDL
transfer if available. Raw 1.5 GiB transfer is not safe on that Mac link.

## Rebuild The Excluded Tensors Later

1. Install the pinned Qwen3-8B revision.
2. Restore code and `reference_cache`.
3. Re-run the B3 patch fitting with the same seed and PatchKV configuration.
4. Recreate S11 full-vocabulary rows only if historical numerical diagnostics
   are explicitly needed.

Exact bytewise reproduction of refitted patches is not guaranteed.

## Next Machine First Steps

1. Install environments from the frozen pip records and verify CUDA/toolkit
   versions.
2. Download the exact model and dataset revisions from the source manifests.
3. Run a small forward/timing equivalence check.
4. Rerun `none` plus the intended update condition in the same process.
5. Do not pair any new-machine row with a B300 row. Every paired condition must
   be rerun together on the new machine.

## Pairing Rule

B300 results are frozen as one run. A future B300/B200 is a different run even
if the hardware name matches. No cross-machine row-level pairing is allowed.

## Final Transfer Accounting

Each successful synchronization must include a SHA-256 manifest of transferred
files and report:

- file count
- total bytes
- failed count, which must be zero

Do not delete any B300 source file. The machine is being reclaimed, not
cleaned.
