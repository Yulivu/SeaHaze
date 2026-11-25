# Local Repository Migration Record

Date: 2026-11-25

## Scope

Move the local checkout of ACL_SeaHaze without cloning it or changing the
remote experiment contract:

- Source: `/Users/yuli/Documents/ChatGPT/ACL_SeaHaze`
- Target: `/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`
- B300 code path, unchanged: `/data/yuli/code/ACL_SeaHaze`
- B300 synchronization method, unchanged: git bundle

Local experiment edits are paused during the migration. Existing untracked
experiment files are preserved but are not folded into migration commits.

## Pre-Migration Inventory

- Branch: `main`
- HEAD: `9a057a1f71905939239cb3e3a812732dbdeca8fb`
- HEAD subject: `S10: stage U analysis, detector reuse, stage M builder`
- Tracked files: 133
- All regular files, including ignored files: 27,113
- Ignored/untracked status entries: 26,837
- Tracked working-tree diff: empty
- Untracked files:
  - `PLANNER_STATUS.md`
  - `scripts/run_s10_27b.sh`
- Total checkout size: 810 MB
- `.venv` size: 806 MB
- `.git` size: 1.1 MB

The exact HEAD, status, tracked path list, ignored path list, complete regular
file list, tracked diff, and SHA-256 values for the two untracked files plus
`scripts/s10_analyze_u.py` are stored outside the repository at:

`/Users/yuli/Desktop/Research/migration-records/ACL_SeaHaze_20261125/`

## Process Audit

- No local process has the source checkout as an open path after the audit.
- The B300 S10 queue remains active under the `/data/yuli` project paths.
- The active B300 worker has cwd `/data/yuli/code/ACL_SeaHaze` and does not
  reference the old local macOS path.
- The external B300 GPU tenant and the running project queue were not stopped.

## Environment Rule

The source `.venv` is part of the full checkout copy for fidelity, but it must
be removed and rebuilt at the target because its console-script shebangs and
interpreter symlinks contain source-path references. A copied environment is
not accepted as migrated.

## Copy Verification

The first rsync attempt was rejected by the system rsync before it copied any
files because this macOS rsync does not support the requested `-A`/`-X`
combination. The target was still empty. The checkout was then copied with
macOS `ditto`, which preserves extended attributes, ACLs, permissions, and
resource metadata.

Immediately after the copy:

- Source and target HEAD: `299db108e22fcd999de6673bdc2d5b71b38cde82`
- Branch: `main`
- Working tree: the same two untracked experiment files; no tracked diff
- Tracked paths: 134 at both source and target
- Regular files: 27,119 at both source and target
- Complete relative path manifests: identical
- SHA-256 values for `PLANNER_STATUS.md`, `scripts/run_s10_27b.sh`, and
  `scripts/s10_analyze_u.py`: identical
- `git fsck --no-progress --no-dangling`: clean
- `.git`, `data`, and `docs`: present at the target

The exact post-copy file list is stored next to the pre-copy inventory in the
same migration-records directory.

## Rebuilt Environment

The copied `.venv` was moved out of the checkout before any target-side test
execution. A fresh environment was created with:

```bash
uv sync --frozen --extra dev
```

The extra is required because `pytest` and `ruff` are optional development
dependencies in `pyproject.toml`. Verification of the rebuilt environment:

- Python: 3.12.16
- `sys.prefix`: `/Users/yuli/Desktop/Research/projects/ACL_SeaHaze/.venv`
- Installed import: `/Users/yuli/Desktop/Research/projects/ACL_SeaHaze/src/seahaze/__init__.py`
- `pytest`: 8.4.2
- `ruff`: 0.17.6
- `pytest` and `seahaze` console-script shebangs point to the target `.venv`
- No source-path reference remains under the rebuilt `.venv`

## Pre-Retirement Validation

The source checkout remained read-only through validation of the target. The
target checkout then passed:

- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q`: 27 passed,
  1 skipped
- `.venv/bin/ruff check src scripts tests`: all checks passed
- `git diff --check`: clean
- Git status: only the two pre-existing untracked experiment files
- `bash -n scripts/run_s10_27b.sh`: clean
- `lsof +D` on the source checkout: no local process held the source path
- Source directory and source `.git`: read-only (`dr-xr-xr-x`)
- `PROJECTS.yaml`: parsed successfully with the new `acl_seahaze` entry
- B300 queue PID 237184: active, with worker cwd
  `/data/yuli/code/ACL_SeaHaze`; no B300 process referenced the old local path

The structured pytest result is stored as `pytest-final.xml` in the migration
records directory.

## Source Retirement

After validation, the source directory's user-write permission was restored
and the exact path `/Users/yuli/Documents/ChatGPT/ACL_SeaHaze` was moved to:

`/Users/yuli/.Trash/ACL_SeaHaze_20261125`

- The old source path no longer exists.
- The retired source remains recoverable in the macOS Trash.
- No ACL was changed on `Documents` or `ChatGPT`.
- No command used a wildcard or a parent-directory deletion.
- The lowercase `acl-seahaze` scaffold was not targeted by the move. It was
  not present in `Documents/ChatGPT` at the final check.
- New local sessions must use
  `/Users/yuli/Desktop/Research/projects/ACL_SeaHaze` as their working
  directory.
- B300 remains on `/data/yuli/code/ACL_SeaHaze` and continues to use git
  bundles for synchronization.
