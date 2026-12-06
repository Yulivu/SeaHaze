# Project Status

Project: ACL SeaHaze

Phase: v4 frozen; recovery packaged; ReSet offline code ready; waiting for machine

Updated: 2026-12-06

## Current Research State

- Primary model: Qwen3.8-27B, revision
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.
- Frozen method: `method-freeze-v4`.
- Frozen functional commit: `38d034a`.
- Detection: D-1, first two candidate targets, threshold `-2.0`, consistency
  filter, latest update after filtering.
- Automatic action span: attention threshold `0.05`; use the complete
  Supplement 31 selection file.
- VS-P: `r = exp(4)`, `g = 16`; amplification from non-user tokens only.
- Decoding: batch 1, greedy, bf16, one GPU1 process.
- GPU0 is outside project scope and must never be inspected or modified.

## Supplementary Results

Supplement 35 is complete:

- P1 multi-rule non-interference: PASS.
- P2 single-rule non-regression: PASS.
- Ji R=8 VS-P changed correct: `128/134`.
- Ji R=8 VS-P keep: `61/67`.
- Development-set-two VS-P target total: `176/228`.
- Development-set-two VS-P keep: `114/120`.
- Development-set-two VS-P hard negative: `93/102`.
- VS-P minus OURS-v3 target-total paired point estimate: `0.0`, 95% interval
  `[-0.013158, 0.013158]`.

Supplement 34 recovery packaging is complete:

- Package self-check: `40/40` judgments matched.
- Manifest entries: `51,399`.
- Manifest/file mismatches, missing files, extra files, invalid symlinks: zero.
- Git bundle contains `method-freeze-v1`, `v2`, `v3`, and `v4`.
- Compressed package size: `175,072,577` bytes, about 167 MiB.

## Recovery Package

The full package is stored in the project owner's Google Drive:

- Folder: `ACL_SeaHaze_recovery_20261204`
- File: `ACL_SeaHaze_recovery_20261204.tar.gz`
- Expected bytes: `175,072,577`

The convenience share link created on 2026-12-04 was set to expire after seven
days. Expiration does not remove the file from the owner's Drive. On a new
machine, sign in to the same Google account and search Drive for the folder or
file name above. Do not rely on the expiring share URL.

When the old server still exists, the source copy is:

`/data/yuli/runs/s34/ACL_SeaHaze_recovery_20261204.tar.gz`

Local recovery components and reports are under:

`artifacts/s34_recovery_20261204/`

The local directory does not contain the final archive, but it contains the
full Git bundle, documentation archives, audit, and reproduction document.

## New-Machine Retrieval

1. Sign in to the project owner's Google Drive account.
2. Search for `ACL_SeaHaze_recovery_20261204.tar.gz`.
3. Download it and confirm the size is `175,072,577` bytes.
4. Extract it and read `复现说明.md`.
5. Run the manifest check before executing any experiment.
6. Clone `source/ACL_SeaHaze-all.bundle` and verify all four freeze tags.
7. Restore the packaged run trees and model/data sources exactly as documented.
8. Run the packaged recovery self-check before starting new work.

Do not ask for a replacement link until checking the owner's Drive directly.

## Next Phase

The next research phase is expected to begin benchmark construction for the new
week. It must use the frozen v4 method and must not tune on the new held-out
data.

The detailed week-one taskbook is `docs/project/P1_ReSet_第一周总任务书_20261207.md`.
Offline implementation status and execution order are in
`docs/project/P1_RESET_IMPLEMENTATION_20261206.md`.

The ReSet package includes CPU-tested implementations for S0-S6 adapters, S8
reporting, and S9 gates. External API and local model scripts require explicit
execution flags and environment authorization. Structural phrase-table,
sampling, construction, scoring, ledger, baseline, agreement, realism, and gate
tests pass locally. The first machine-dependent action remains the frozen D-1
automatic-detection integration on the new item schema.

Before writing the benchmark taskbook:

1. Recover the package and confirm all four freeze tags.
2. Read `复现说明.md`, the S35 final report, and the frozen question/data
   manifests.
3. Reuse all prior exclusion lists; do not select previously used PIPPA records.
4. Separate construction, validation, and final evaluation gates.
5. Keep private rows and generated text private in every aggregate report.

No GPU benchmark evaluation should start until the benchmark construction
taskbook and held-out evaluation protocol are explicit.
