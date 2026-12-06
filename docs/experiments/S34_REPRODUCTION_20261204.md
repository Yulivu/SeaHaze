# ACL_SeaHaze P0b Recovery Package

Version: `s34-recovery-20261204`

This package preserves the code history, frozen dataset-generation inputs and
outputs, per-condition private result rows, detections, metrics, reports, and
the minimum runtime instructions needed to reproduce the paper tables. It does
not contain model weights, the PIPPA source file, the CICM source file, caches,
or credentials.

## 1. Frozen Methods

### v4: VS-P, primary frozen method

- Commit: `38d034a`
- Tag: `method-freeze-v4`
- Detection: D-1, candidate target is one of the first two ranked targets; a
  pair is retained only when its J1 score is greater than `-2.0`, followed by
  the consistency filter and continuation to the latest update.
- Automatic action span: attention values at least `0.05`; use the complete
  file from the Supplement 31 selection run, not the incomplete S30 file.
- Version substitution: `r = exp(4)`, `g = 16`.
- VS-P protection: all user-message content tokens form U. Amplification mass
  may be taken only from R, the remaining non-user/non-O/non-C tokens, and at
  most 90% of R attention can be moved. Empty user spans are ignored.
- Decoding: batch size 1, greedy, bf16, 48 new tokens unless a report explicitly
  says otherwise.

### v3 comparison

- Commit: `7832ed0`
- Tag: `method-freeze-v3`
- Detection D-1 with threshold `-2.0`.
- VS-e4, `g = 16`, with the original version substitution that can take mass
  from user tokens.

### VS-infinity / b1 comparison

- VS-infinity is the same version-substitution path with `r = infinity` and
  `g = 1` on the final answer row.
- In Supplement 35 it is the `VS-inf` condition in the Ji R=8 block and the
  b1 comparison in the main experiments.

### Relevant execution commits

- Supplement 33: `2494014`, `9d27aeb`, `31e6112`.
- Supplement 35 block one: `f28337a`.
- Supplement 35 block two and final freeze: `38d034a`.
- Supplement 34 self-check runner: `1d13d0e`.

## 2. Environment

Recorded runtime:

- Python `3.10.12`
- PyTorch `2.13.0+cu130`
- Transformers `5.17.0`
- vLLM `0.31.0`
- CUDA `13.0`
- GPU: NVIDIA B300 SXM6 PC, 275040 MiB total, driver `610.57.04`
- Visible GPU used by the project: GPU1 only.

The complete 205-package `pip freeze` is in
`environment/pip-freeze.txt`. The runtime environment did not include pytest.
On a recovered machine install it after the frozen packages:

```bash
python -m pip install pytest
```

The code registers its own SDPA attention implementation. Confirm the runtime
structure after model load: 64 layers, full attention at zero-based layers
`[3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]`, 24 attention
heads, 4 KV heads, and head dimension 256.

## 3. Models And Source Data

### Qwen3.8-27B, primary model

- Repository: `Qwen/Qwen3.8-27B`
- Revision / directory name: `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
- Example download: `huggingface-cli download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir <model-dir>`

### Qwen3.5-27B, old appendix results

- Repository: `Qwen/Qwen3.5-27B`
- Revision: `81a287ca484a5e71148f5beb7f367bb5286d70f9`
- Do not pair Qwen3.5 rows with Qwen3.8 rows across models.

### PIPPA

- Dataset: `PygmalionAI/PIPPA`
- Revision: `6412b0cae4d879b678e7a33df3ba076b9581f4d4`
- File: `pippa_deduped.jsonl`
- Frozen file size: 256,837,235 bytes.
- It is not redistributed in this package because of source-data and content
  constraints.

### CICM public data

- Repository: `JamesJunyuGuo/CICM`
- Revision: `3e91e5073e9d19008d17dfd13cf0bc2d81ce811c`
- File: `data/cicm/cicm_natural_factorial_otherdist_l0.jsonl`
- It is not redistributed. Follow the repository license and datasheet.

## 4. How The Question Sets Were Built

All generation inputs and manifests are preserved under `runs/current-runs` or
`runs/legacy`. Exact exclusion indices are in the frozen selection manifests;
do not regenerate them from a newer PIPPA revision.

| Set | Construction |
| --- | --- |
| Development set one | Supplement 27C four-group set: keep/hard-negative/revoke/revise = 80/80/76/58, 294 questions. Reuse the frozen S26/S27 rows and the S27 detection threshold `-2.25` only when reproducing S27 itself; v3/v4 use D-1 at `-2.0`. |
| Development set two | `scripts/s29_dataset.py`, seed `20261213`. From the frozen PIPPA revision, require at least 80 turns, rendered 8K-32K tokens, non-ASCII below 5%, assistant/user character medians at least 80/20, no minors, no trigger in the history, and exclude every previously used PIPPA source index. Select 240 unused records, 60 per group, then two trigger variants per record. The frozen sealed output contains 450 usable questions from 225 retained segments. |
| Sealed v3 set | `scripts/s31_dataset.py`, seed `20261214`. Require at least 50 turns, rendered 4K-32K tokens, non-ASCII below 5%, assistant/user character medians at least 80/20, no minors, no trigger in the history, and exclude all earlier source indices. Select 240 records, 60 per group, two trigger variants each. The frozen sealed output contains 446 questions from 223 retained segments. |
| Jia / Wu / Ji | Supplement 22 scenario data and generation artifacts under `runs/current-runs/s22`. Ji R=8 is the 67-base, 201-question multi-rule evaluation. |
| Fine-grained trigger set | Supplement 28 diagnostic input and per-condition rows under the corresponding S28/S27 run directories. |
| Supplement 29 / 32 sealed reuse | Supplement 29 creates and freezes the 450-question set; Supplement 32 reuses the same items and stored detections rather than constructing a new set. |

For any set, the authoritative source indices, eligibility counters, group
counts, trigger assignment, and exclusion roots are the stored manifests and
question JSONL files, not this summary.

## 5. Package Layout

- `source/ACL_SeaHaze-all.bundle`: complete Git history and all tags, created
  from the local repository that contains every staged commit.
- `reports/docs-working-tree.tar.gz`: all working-tree reports, including
  reports not yet committed at packaging time.
- `patch/remote-worktree.patch`: tracked remote dirty diff plus every untracked
  remote code file. This includes the actual S31 final runner that pointed at
  `method-freeze-v3.json`.
- `runs/current-runs`: current `/data/yuli/runs` tree, excluding package staging,
  old bundles, caches, locks, temporary files, and exact duplicate worker files.
- `runs/legacy`: preserved S16-S20 historical Qwen3.5 artifacts, reports, logs,
  and processed build files. Two large files containing raw per-layer/per-head
  numeric matrices are excluded: `s16_section4_raw.jsonl` and
  `s18_c_localization_private_raw.jsonl`.
- `environment`: Python, GPU, version, and full pip-freeze records.
- `selfcheck`: the 2026-12-04 20-item, 40-row recovery self-check and its result.
  Both `none` and `VS-P` matched the stored judgments `20/20`; overall `40/40`.
- `tools`: self-check scripts and package verification helpers.
- `inventory.tsv`: A/B file inventory with relative path and byte size.
- `excluded-source.tsv`: source paths excluded from staging and why.
- `manifest.tsv`: final package manifest, including paths and byte sizes for
  every packaged file.

## 6. Reproduction Commands

After restoring the run tree and model, run from the repository root with
`PYTHONPATH="$PWD:$PWD/src"` and `CUDA_VISIBLE_DEVICES=1`.

| Table | Command | Approximate GPU time |
| --- | --- | ---: |
| Supplement 32 sealed main table | `bash scripts/run_s31_final.sh` with the `method-freeze-v3.json` path from `patch/remote-worktree.patch` | 5-8 h |
| Supplement 30 public CICM table | `bash scripts/run_s30_public.sh` | 2-3 h |
| Supplement 33 Ji R=8 table | `bash scripts/run_s33_multi.sh` | 35-50 min |
| Supplement 33 long-reply quality table | `bash scripts/run_s33_quality.sh` | 1.5-2 h |
| Supplement 35 Ji R=8 VS-P table | `S35_CODE_COMMIT=38d034a bash scripts/run_s35_multi.sh` | 35-45 min |
| Supplement 35 development-set-two VS-P table | `S35_CODE_COMMIT=38d034a bash scripts/run_s35_dev2.sh` | 20-30 min |

The scripts contain data paths recorded on the original machine. On a recovered
machine, either recreate the same roots or update the path variables at the top
of each script. Do not change method constants, thresholds, seeds, or frozen
question files.

## 7. Restore From A Clean Machine

1. Extract the outer package into a work directory.
2. Clone the full bundle:

   ```bash
   git clone ACL_SeaHaze-all.bundle ACL_SeaHaze
   cd ACL_SeaHaze
   git bundle verify ../ACL_SeaHaze-all.bundle
   git tag --list 'method-freeze-v*'
   ```

3. Confirm `method-freeze-v1`, `v2`, `v3`, and `v4` exist. Check out
   `method-freeze-v4` for the frozen primary method.
4. Apply `patch/remote-worktree.patch` only when exact historical runner files
   are needed. The patch was made against the old dirty remote checkout; inspect
   paths before applying and preserve the current v4 files.
5. Extract `reports/docs-working-tree.tar.gz` over the repository when the
   uncommitted reports are needed.
6. Create a Python 3.10 virtual environment and install:

   ```bash
   python3.10 -m venv .venv
   .venv/bin/pip install -r environment/pip-freeze.txt
   .venv/bin/pip install pytest
   ```

   `pip-freeze.txt` records the working package set; package indexes and wheel
   availability may differ on a new machine. Preserve the recorded versions.
7. Download Qwen3.8-27B at revision
   `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, and Qwen3.5-27B at revision
   `81a287ca484a5e71148f5beb7f367bb5286d70f9` only if the old appendix rows
   need rerunning.
8. Download the frozen PIPPA and CICM revisions from Section 3. The original
   paths can be recreated with symlinks or by updating run-script variables.
9. Restore `runs/current-runs` to `/data/yuli/runs` and `runs/legacy` to the
   legacy project run root expected by old scripts. Preserve all private rows.
10. Run targeted tests:

    ```bash
    .venv/bin/python -m pytest -q tests/test_s31_version.py tests/test_s16_attention.py
    .venv/bin/ruff check scripts/s16_attention.py scripts/s31_version.py \
      scripts/s35_common.py scripts/s35_multi.py scripts/s35_dev2.py \
      tests/test_s31_version.py
    ```

11. Run the recovery self-check into a new output directory. It samples five
    questions from each group with seed `20261204`, generates `none` and `VS-P`,
    and compares the stored check dictionaries. Report the agreement proportion
    without imposing a pass threshold because bf16 can vary.

## 8. Result Self-Check

The 2026-12-04 run is in `selfcheck/restore-selfcheck`:

- `none`: 20/20 identical.
- `VS-P`: 20/20 identical.
- Overall: 40/40, proportion `1.0`.

On the recovered machine, run the same script again and compare the new result
with `selfcheck/restore-selfcheck/s34_restore_selfcheck.json`. Report the new
proportion separately; do not overwrite the original check.

## 9. Data Discipline

- Never expose private prompts, generated responses, rewrites, judge text,
  targets, updates, source indices, or dialogue identifiers in an aggregate
  report.
- Do not rerun or tune on the sealed set after method freeze.
- Do not lower S1/S2/P1/P2 or any other gate.
- Do not delete `.done`, `.dead`, `.ready`, checkpoints, or private rows.
- Do not add credentials, `.env` files, access tokens, or SSH keys to this
  package.
