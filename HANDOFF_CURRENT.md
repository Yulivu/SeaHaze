# ACL_SeaHaze Current Handoff

Updated: 2026-12-06

## Canonical Project

Use only:

`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`

Keep one branch, `main`, and one worktree at this path. Do not recreate historical
suffix directories, branches, or permanent worktrees. Preserve the historical
untracked `runs/`, `artifacts/`, reports, and source files in the local worktree.

## Current State

The project has completed the supplement sequence through Supplement 35 and the
Supplement 34 recovery package.

Latest functional state:

- Frozen method: `method-freeze-v4`.
- Frozen functional commit: `38d034a`.
- Detection: D-1 with threshold `-2.0`.
- VS-P: `r = exp(4)`, `g = 16`, amplification only from non-user R tokens.
- P1 multi-rule non-interference: PASS.
- P2 single-rule non-regression: PASS.

Primary S35 results:

- Ji R=8: none / VS-inf / OURS-v3 / VS-P changed correct =
  `3 / 114 / 121 / 128` of 134.
- Ji R=8 keep: `63 / 63 / 44 / 61` of 67.
- Development set two: OURS-v3 and VS-P target totals are both `176/228`.
- Development set two keep: `113/120` versus `114/120`.
- Development set two hard negative: `91/102` versus `93/102`.
- VS-P minus OURS-v3 target-total paired point estimate is `0.0`, with 95%
  interval `[-0.013158, 0.013158]`.

Read the full reports before new experiments:

- `docs/experiments/S35_FINAL_REPORT_20261204.md`
- `docs/experiments/S33_FINAL_REPORT_20261204.md`
- `docs/experiments/S32_FINAL_REPORT_20261204.md`

## Recovery Package: Required New-Machine Entry Point

The complete recovery package is `ACL_SeaHaze_recovery_20261204.tar.gz`.

Location:

- Google Drive folder: `ACL_SeaHaze_recovery_20261204`
- Google Drive file: `ACL_SeaHaze_recovery_20261204.tar.gz`
- Expected size: `175,072,577` bytes, about 167 MiB.

The share URL made for the original transfer was temporary. Its seven-day expiry
does not delete the file from the owner's Drive. On a new machine, sign in to
the same Google Drive account and search for the exact folder or file name. Do
not depend on the expiring URL. If the owner account cannot find it, first use
Drive search by the exact file name before generating another link.

While the old server is still alive, the source archive is:

`/data/yuli/runs/s34/ACL_SeaHaze_recovery_20261204.tar.gz`

The local project also retains recovery components under
`artifacts/s34_recovery_20261204/`, including the full Git bundle and reports.
The reproduction and audit reports are tracked in `docs/experiments/` as
`S34_REPRODUCTION_20261204.md` and `S34_AUDIT_REPORT_20261204.md`. The final
archive itself is not retained locally.

Package verification performed on 2026-12-04:

- Manifest entries: `51,399`; actual payload files: `51,399`.
- Missing files: `0`.
- Size mismatches: `0`.
- Extra files: `0`.
- Invalid symlinks: `0`.
- Credential-like names and token-pattern matches: `0`.
- Recovery self-check: `none` `20/20`, VS-P `20/20`, total `40/40`.
- Git bundle: `method-freeze-v1`, `v2`, `v3`, `v4` all present and verified.

New-machine retrieval:

1. Download the package from the owner's Drive.
2. Confirm exactly `175,072,577` bytes.
3. Extract and read the top-level `复现说明.md` before changing any path.
4. Validate `manifest.tsv` against the extracted payload.
5. Clone `source/ACL_SeaHaze-all.bundle` and verify all four freeze tags.
6. Restore model/data sources from the versions in `复现说明.md`; model weights
   and raw PIPPA/CICM sources are intentionally not in the archive.
7. Run the packaged recovery self-check before starting benchmark work.

Do not calculate or report SHA256.

## Frozen Method And Boundaries

Use Qwen3.8-27B revision
`37561816e66b5b9153b1b64c10968c18c1e6f4a0`.

- D-1 keeps the first two candidate targets and uses score `> -2.0`, then the
  consistency filter and latest update.
- The automatic action span uses the complete Supplement 31 selection file and
  attention threshold `0.05`.
- VS-P uses `r = exp(4)`, `g = 16`; the user-message content mask is protected.
- Decode with batch size 1, greedy, bf16, and 48 new tokens unless a taskbook
  explicitly freezes another length.
- Use one GPU1 process. Never inspect, monitor, or modify GPU0.
- Do not retune v4, alter frozen thresholds, or select settings on held-out data.

## Next Week: Benchmark Construction

The expected next phase is benchmark construction, not another method search.

The week-one ReSet taskbook is now tracked at:

`docs/project/P1_ReSet_第一周总任务书_20261207.md`

The offline implementation status and tomorrow's execution order are:

`docs/project/P1_RESET_IMPLEMENTATION_20261206.md`

Start CPU-only:

1. Recover the package and confirm the freeze environment.
2. Run `scripts/reset_s0_precheck.py` and the full local test suite.
3. Read the frozen data manifests and the exclusion lists in the recovered run
   trees.
4. Define the benchmark’s source pool, exclusions, group quotas, trigger
   variants, construction recipe, validation checks, and final evaluation gate.
5. Separate construction from evaluation. Do not expose held-out final items to
   method selection.
6. Build a CPU inventory and sample report before requesting GPU work.

No GPU benchmark evaluation should start until a taskbook gives the exact
construction recipe, gating rule, and reporting format.

## Server

The SSH endpoint changes and must never be committed. The user supplies the host
in the session. The user and port are operational state, not repository content.

Remote code and run roots used by the previous phase:

- code: `/data/yuli/code/ACL_SeaHaze`
- current runs: `/data/yuli/runs`
- legacy S16-S20 artifacts: `/data/yuli/projects/ACL_SeaHaze`
- Python: `/data/yuli/envs/vllm/bin/python`

If the server is recycled, recover from the package first and do not assume the
old checkout or run paths still exist.

## Hard Rules

- Use GPU1 only; never inspect or touch GPU0.
- One GPU1 process, batch size 1, greedy, bf16.
- Do not interrupt a healthy run.
- Do not use held-out data for tuning.
- Do not lower or redefine frozen gates.
- Do not expose private prompts, responses, rewrites, judge outputs, targets,
  update text, dialogue IDs, or credentials.
- Do not commit hostnames, IPs, keys, tokens, access URLs, or `.env` files.
- Do not calculate or report SHA256.
- Do not delete checkpoints, private rows, `.done`, `.dead`, `.ready`, historical
  runs, artifacts, or the full Git bundle.

## Immediate Next Actions

1. Keep this handoff and `PROJECT_STATUS.md` current.
2. When the benchmark taskbook arrives, first perform the CPU recovery check and
   source/exclusion inventory.
3. Write the benchmark construction spec before running any model condition.
4. Do not start a final evaluation until the construction and held-out protocol
   are frozen.
