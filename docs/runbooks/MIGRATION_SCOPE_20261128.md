# ACL_SeaHaze migration scope (2026-11-28)

> **Superseded by reply 2 on 2026-11-28.** The approved transfer now excludes
> the B3 PatchKV tensors and S11 full-vocabulary tensors, and is about
> `1.5 GiB`. See `docs/runbooks/MIGRATION_HANDOFF_20261128.md` for the
> binding scope. The information below is retained only as decision history.

## Decision

Use the conservative exact-evidence migration scope: approximately **506 GiB**
from the B300 project data root.

Do not classify the fitted PatchKV patch files as disposable cache. They contain
the fitted MLP patch tensors themselves. CSV and JSON summaries record outcomes,
but cannot reconstruct those tensors. Re-fitting requires the model, source
questions, and reference generation, and is not guaranteed to reproduce exact
bytes.

## Include

From `/data/yuli/projects/ACL_SeaHaze`:

- `data/`: prepared questions and other non-raw project inputs, about `99 MiB`
- `runs/`: all frozen results, about `505 GiB`
- `logs/`: execution logs, about `1.3 MiB`
- `imported_pro6000/`: historical non-patch results, about `59 MiB`
- `e0/`: inference-only exploratory evidence, about `73 MiB`
- `artifacts/`: manifests and third-party references, about `2 MiB`

The most important tensor contents inside `runs/` are:

- `runs/stage_b/b300-b3-rules-recompute-20261124-r1/patch_cache/*.pt`
  - All `72` fitted PatchKV patches
  - `486.00 GiB`
  - Must travel with `reference_cache/*.jsonl`, `stage_b_rules_b3.csv`,
    `stage_b_summary.json`, and `RESULT_NOTE.md`
- `runs/s11/**/full_vocab_rows/*.pt`
  - Exact full-vocabulary diagnostic rows
  - About `17.8 GiB`

Also migrate the code repository, including `.git`, and the local `main` branch.
A verified `git bundle` is sufficient for code; copy the working tree too if
uncommitted user files must move.

## Exclude

These are reproducible and should not be migrated:

- Model weights under `/data/yuli/models/` or `/data/models/`
- Raw/downloadable datasets under `/data/yuli/raw_data/`
- Python virtual environments under `/data/yuli/envs/`
- `cache/vllm/` compilation and kernel-autotune cache
- `__pycache__/`, `.pytest_cache/`, and `.ruff_cache/`

## Size alternatives

| Scope | Approximate size | Consequence |
|---|---:|---|
| All `.pt` tensors and all non-cache project files | `506 GiB` | Exact results and diagnostics reusable without refitting |
| Exclude all `.pt` tensors | `1.4 GiB` | Summary results remain, but exact patch/forward diagnostics require reruns |
| Keep B3 patches, exclude S11 full-vocab rows | `488 GiB` | B3 patch reuse remains possible; old S11 numerical diagnostics require reruns |

Choose `506 GiB` unless destination storage is genuinely insufficient.

## Transfer pattern

Use an rsync destination supplied later; do not copy to the Mac.

```bash
rsync -a --info=progress2 \
  --exclude='cache/' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='.ruff_cache/' \
  /data/yuli/projects/ACL_SeaHaze/ DESTINATION:/path/to/ACL_SeaHaze-data/

rsync -a --info=progress2 \
  /data/yuli/code/ACL_SeaHaze/ DESTINATION:/path/to/ACL_SeaHaze-code/
```

Wait until active GPU writers reach a frozen checkpoint before the final rsync.
Verify destination file counts and directory sizes rather than spending time
computing hashes for hundreds of GiB.
