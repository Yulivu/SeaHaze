# ACL_SeaHaze Current Handoff

Updated: 2026-12-02

## Project Identity

This is the single canonical local project directory:

`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`

There must be only one ACL_SeaHaze project directory. Do not create permanent
folders named `ACL_SeaHaze_s21`, `ACL_SeaHaze_s22`, `ACL_SeaHaze_s24`,
`ACL_SeaHaze_s27`, or similar.

Historical stages are stored as Git branches in this one repository. They are not
separate projects.

## Local Consolidation State

The five former worktree directories were archived and removed on 2026-12-02.
Only the main worktree remains:

`git worktree list` currently returns only:

`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`

All branches remain in `.git`:

- `main`: `6522c1b`
- `s21-link`: `c299465`
- `s22-link`: `50c7118`
- `s22-n1`: `facee7f`
- `s24-replay`: `a14c731`
- `s27-auto`: `b740f55`

The current S27 code and handoff are on branch `s27-auto`. They are not checked
out in the main worktree. Inspect them without creating another directory:

```bash
git show s27-auto:scripts/s27_recheck.py
git show s27-auto:scripts/s27_select.py
git show s27-auto:scripts/s27_rerun.py
git show s27-auto:HANDOFF_S27_20261202.md
```

The main worktree has existing user changes and untracked files. Do not reset,
checkout over, or delete them. Do not switch `main` to another branch until these
changes are separately committed or stashed with user approval.

If local edits to `s27-auto` become necessary, use a temporary worktree under
`/tmp`, finish and commit there, then remove that temporary worktree. Do not leave
permanent suffix directories under `projects/`.

## Consolidation Backup

Verified backup:

`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze/artifacts/consolidation_20261202`

It contains:

- `all-branches.bundle`: complete Git history for all six branches
- `worktree-list-before.txt`: original worktree state
- five `*_status.txt` files
- five complete worktree tarballs under `worktrees/`

The bundle was verified as complete. The tarballs were listed successfully.

## Current Research Task

Project: ACL_SeaHaze

Current task: P0b Supplement 27 on Qwen3.8-27B.

S27 has three stages:

1. 27A: re-run saved J1 judgment pairs, save first token, yes/no logits, score
   `s`, and private generated continuations.
2. 27B: select one detection method on CPU using fixed parsing, score threshold,
   chain filtering, natural recall, and keep/hard-negative caps.
3. 27C: run `none`, `explicit`, `M1-r-auto`, `b1-auto`, `D16n-auto`, and
   `rewrite-auto` in the same GPU run, then report counts, paired intervals,
   AU1R-AU4R, rewrite cost, and error split.

## Live State At The Last Check

- R8 completed: `2226/2226`
- 27A was running on GPU1
- GPU1 was about 95% utilized and using about 99,954 MiB
- 27A first-forward progress file existed
- 27A generation progress and final report did not exist yet
- 27B and 27C had not started

Verify this state again before reporting or intervening.

## Queue Priority

Remote queue:

`/data/yuli/runs/s26/queue/queue.json`

Priority:

`R8 -> 27A-j1-recheck -> 27B-select -> 27C-auto-rerun -> 05-cicm -> 08-personamem`

R8 is complete. 27A should be active. 27B and 27C have real commands and ready
markers. CICM and PersonaMem remain deferred until 27C completes.

Important queue files:

- `/data/yuli/runs/s26/queue/beat.json`
- `/data/yuli/runs/s26/queue/state.json`
- `/data/yuli/runs/s26/queue/supervisor.log`
- `/data/yuli/runs/s26/state/`

Never add a placeholder item with `cmd: true` and `ready: []`. The queue runner
treats an empty ready list as satisfied.

## Remote Server

The SSH endpoint changes. Do not store the host, IP, password, token, or access URL
in this repository. Ask the user for the current host in the new conversation.

Verified connection facts:

- user: `root`
- current port: `16163`
- key: `~/.ssh/id_ed25519_haiyi`
- old aliases `b300` and `haiyi-b300` may be stale

Connection shape:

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
- Do not inspect, monitor, report, or intervene on GPU0.
- Run one GPU1 process only.
- Batch size 1, greedy decoding, bf16.
- Do not interrupt a healthy queue item.
- Do not use Mistral.
- Do not change frozen prompts, thresholds, conditions, or gates.
- Do not use sealed data.
- Do not calculate or report SHA256.
- Do not expose generated replies, rewrites, judge output, target text, update
  text, hostnames, IPs, credentials, or private prompts.
- Preserve all checkpoints and private rows.

## S27 Outputs

27A:

- `/data/yuli/runs/s26/s27/recheck/first_progress.json`
- `/data/yuli/runs/s26/s27/recheck/generate_progress.json`
- `/data/yuli/runs/s26/s27/recheck/j1_recheck_private.jsonl`
- `/data/yuli/runs/s26/s27/recheck/generated_responses_private.jsonl`
- `/data/yuli/runs/s26/s27/recheck/s27_j1_recheck_report.json`

27B:

- `/data/yuli/runs/s26/s27/select/s27_selection.json`
- `/data/yuli/runs/s26/s27/select/selected_detections_private.jsonl`

27C:

- `/data/yuli/runs/s26/s27/rerun-smoke/s27_rerun_metrics.json`
- `/data/yuli/runs/s26/s27/rerun/rewrites_private.jsonl`
- `/data/yuli/runs/s26/s27/rerun/responses_private.jsonl`
- `/data/yuli/runs/s26/s27/rerun/rows/`
- `/data/yuli/runs/s26/s27/rerun/s27_rerun_metrics.json`

## Next Actions

1. Check `beat.json`, R8 completion, 27A progress, and GPU1 only.
2. Read the 27A report when complete and report aggregate results only.
3. Confirm 27B selects a method and threshold under the frozen caps.
4. Confirm 27C runs the smoke before the full same-run comparison.
5. Report counts, target totals, paired intervals, AU results, rewrite cost, and
   error split without private text.
6. Update project reports and commit scoped documentation.
7. Resume CICM or PersonaMem only after 27C is complete.

## Failure Handling

1. Read the active item log under `/data/yuli/runs/s26/state/`.
2. Inspect progress, `.dead`, and private outputs.
3. Do not overwrite completed rows.
4. Fix an actual code or path error.
5. Permit a retry only after the cause is understood.
6. Never create a fake `.done` marker.

If the queue process is absent and the queue is not `ALL_DONE`, use the existing
supervisor script rather than starting a second queue process manually.
