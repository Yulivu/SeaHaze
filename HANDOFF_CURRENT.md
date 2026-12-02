# ACL_SeaHaze Current Handoff

Updated: 2026-12-02

## Canonical Project

Use only this local project directory:

`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`

There is exactly one Git branch:

`main`

There is exactly one worktree:

`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`

Do not create permanent worktrees or suffix directories such as
`ACL_SeaHaze_s21`, `ACL_SeaHaze_s22`, `ACL_SeaHaze_s24`, or
`ACL_SeaHaze_s27`.

The earlier stages are now part of `main` history. They are not active branches.

## Branch Consolidation

The consolidation commit before the current handoff documentation is:

`49d2183`

Its merge ancestry contains all former branch tips:

- old main `bca1f74`
- `s21-link` `c299465`
- `s22-link` `50c7118`
- `s22-n1` `facee7f`
- `s24-replay` `a14c731`
- `s27-auto` `b740f55`

All six commits were verified as ancestors of `main`. The final file tree uses
the latest Supplement 27 code.

The former branch names were deleted after their commits became reachable from
`main`. Do not recreate them.

Backup:

`artifacts/consolidation_20261202/`

It contains:

- `all-branches.bundle`: complete history before branch deletion
- five complete worktree tarballs
- main dirty tracked patch
- main untracked source archive
- dirty working-tree snapshot commit `077970e`
- original status and worktree inventories

Do not delete this backup without explicit instruction.

The main worktree still contains historical untracked files from older stages,
including `runs/`, `artifacts/`, and several old source/document files. They are
preserved deliberately. Do not remove them merely to make `git status` clean.

## Current Research Task

Project: ACL_SeaHaze

Current task: P0b Supplement 27 on Qwen3.8-27B.

27A rechecks every saved J1 pair and records first-token/yes-no scores plus a
small private continuation sample.

27B selects one detection method on CPU using chain filtering and frozen
keep/hard-negative caps.

27C runs the selected detection in one same-run comparison:

`none`, `explicit`, `M1-r-auto`, `b1-auto`, `D16n-auto`, `rewrite-auto`

It reports counts, target totals, paired differences, AU1R-AU4R, rewrite cost,
and error split.

## Latest Live State

At the last check:

- 27A completed: `46,785/46,785` first-forward rows
- 27A generated samples: `334/334`
- 27A true-update first-token classes: `100 yes`, `34 no`
- 27A missed true updates: `35` total, `34 no`, `1 yes`
- true-update score `s`: median `1.375`, p10 `-1.0`, p90 `2.75`
- keep score `s`: median `-5.5`, p90 `-2.25`
- hard-negative score `s`: median `-6.375`, p90 `-2.75`
- first-token/archive agreement: `46,784/46,785`
- rendered prompt check: all 3 sampled prompts contained an empty think prefix

27B selected:

- method: `score`
- threshold: `-2.25`
- natural recall: `132/134`
- keep rule detections: `4/80`
- hard-negative rule detections: `4/80`
- selected detections after chain filtering: `3,514`

The 27B report currently records code commit `a14c731` because remote code was
base-checked there while the S27 scripts were copied into that working tree. The
local S27 implementation commits are in `main` ancestry. Keep this provenance
deviation visible until a later report is regenerated with a single commit.

27C was active at the last check. Its one-per-group smoke had completed and the
full run had started. Re-check live files before reporting.

## Queue

Remote queue:

`/data/yuli/runs/s26/queue/queue.json`

Priority:

`27A -> 27B -> 27C -> 05-cicm -> 08-personamem`

R8, 27A, and 27B are complete. 27C is active or should resume next. CICM and
PersonaMem remain deferred until 27C completes.

Important files:

- `/data/yuli/runs/s26/queue/beat.json`
- `/data/yuli/runs/s26/queue/state.json`
- `/data/yuli/runs/s26/queue/supervisor.log`
- `/data/yuli/runs/s26/state/27C-auto-rerun.log`
- `/data/yuli/runs/s26/s27/rerun-smoke/s27_rerun_metrics.json`
- `/data/yuli/runs/s26/s27/rerun/rewrites_private.jsonl`
- `/data/yuli/runs/s26/s27/rerun/rows/`
- `/data/yuli/runs/s26/s27/rerun/s27_rerun_metrics.json`

## Server

The SSH endpoint changes and must not be committed.

Verified connection facts:

- user: `root`
- current port: `16163`
- key: `~/.ssh/id_ed25519_haiyi`
- old `b300` and `haiyi-b300` aliases may be stale

```bash
export SEAHZ_SSH_HOST='provided-by-user'
export SEAHZ_SSH_PORT='16163'
export SEAHZ_SSH_KEY="$HOME/.ssh/id_ed25519_haiyi"

ssh -i "$SEAHZ_SSH_KEY" -p "$SEAHZ_SSH_PORT" root@"$SEAHZ_SSH_HOST"
```

Remote paths:

- code: `/data/yuli/code/ACL_SeaHaze`
- runs: `/data/yuli/runs/s26`
- project data: `/data/yuli/projects/ACL_SeaHaze`
- Python: `/data/yuli/envs/vllm/bin/python`
- Qwen3.8-27B:
  `/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0`

## Hard Rules

- Use GPU1 only.
- Never inspect, monitor, report, or intervene on GPU0.
- Use one GPU1 process, batch size 1, greedy, bf16.
- Do not interrupt a healthy running item.
- Do not add another version or change frozen thresholds.
- Do not use Mistral or sealed data.
- Do not calculate or report SHA256.
- Do not expose generated replies, rewrites, judge output, private prompts,
  target/update text, hostnames, IPs, or credentials.
- Preserve all checkpoints and private rows.
- Never create permanent Git worktrees again.

## Next Actions

1. Read the live queue beat and 27C progress.
2. Confirm GPU1 state and memory.
3. If 27C is healthy, do not interrupt it.
4. When it completes, read `s27_rerun_metrics.json`.
5. Report aggregate counts, target totals, paired intervals, AU1R-AU4R, rewrite
   failures/cost, and error split.
6. Update project status and commit the scoped report on `main`.
7. Only then decide whether to resume CICM or PersonaMem.

## Failure Handling

1. Read the active state log.
2. Inspect progress and private rows without printing them.
3. Do not overwrite completed rows.
4. Fix a confirmed code or path issue.
5. Retry only after understanding the cause.
6. Never create a fake `.done` marker.

If the queue process is absent and the queue is not `ALL_DONE`, use the existing
supervisor script instead of starting a second queue process.
