# ACL_SeaHaze OpenCode Handoff

Snapshot time: 2026-11-25 13:53 Asia/Shanghai

This file is the authoritative handoff for continuing the Supplement 10 work
with OpenCode. Read it before starting any process.

## 1. Workspace And Git

- Local project root:
  `/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`
- Local branch: `main`
- Local commit at the pre-handoff snapshot:
  `401b712ad11dcfab5a14f238945de5c3ab4d4f60`
- B300 code root: `/data/yuli/code/ACL_SeaHaze`
- B300 branch and commit at the snapshot: `main`, `401b712`
- The repository has no configured `origin`. Do not push.
- `PLANNER_STATUS.md` is a pre-existing untracked file. Preserve it and do not
  include it in migration or experiment commits.
- Use explicit `workdir=/Users/yuli/Desktop/Research/projects/ACL_SeaHaze` for
  local command tools. Never use the retired
  `/Users/yuli/Documents/ChatGPT/ACL_SeaHaze` path.
- Every code fix must be a separate local commit.

Before changing code:

```bash
cd /Users/yuli/Desktop/Research/projects/ACL_SeaHaze
git status --short --untracked-files=all
git rev-parse HEAD
```

## 2. Current GPU Work

All GPU work is on Haiyi B300 GPU1:

```text
GPU1 UUID: GPU-95f7bed8-be93-501d-b266-59504ed186d8
```

GPU0 belongs to the host owner. Never stop, modify, or launch work on GPU0.
The user explicitly authorized continuing on GPU1 even when GPU0 occupancy
changes. Never touch `/data/deepseek-v41-1017` processes.

PID files are under:

`/data/yuli/projects/ACL_SeaHaze/logs/`

At the snapshot:

### Stage M

- PID: `248487`
- PID file: `logs/s10_m_r1.pid`
- Log: `logs/s10_m_r1.log`
- Input: `data/processed/s10_m_questions.jsonl`
- Output: `runs/s10/m-r1/rules.jsonl`
- Detector output: `runs/s10/m-r1/detector_rules.jsonl`
- Snapshot progress: `188/360`
- Peak GPU allocation: about `21 GiB`
- Status: running normally

### Qwen3.8-27B Stage P

- PID: `256687`
- PID file: `logs/s10_27b_r1.pid`
- Log: `logs/s10_27b_r1.log`
- Output: `runs/s10/p-27b-r1/`
- Snapshot progress: rules `20/60`
- Peak GPU allocation: about `56.3 GiB`
- The queue runs rules, LME oracle, then LME distractor.
- Status: running normally

GPU1 was using about `77.7 GiB / 275 GiB` at the snapshot. M and 27B are
intentionally concurrent. Do not start another heavy model merely because
short `nvidia-smi` samples show 0% utilization; the M detector alternates
between generation and CPU work.

### T Queue Waiters

- T-5.2 waiter PID: `256756`
  - PID file: `logs/s10_t_natural_after_27b.pid`
  - Waits for `logs/s10_27b_r1.pid` to exit.
  - Then runs `scripts/run_s10_t_natural.sh`.
- T-5.1 ledger waiter PID: `256773`
  - PID file: `logs/s10_t_ledger_after_natural.pid`
  - Waits for the T-5.2 waiter/process to exit.
  - Then runs `scripts/run_s10_t_ledger.sh`.

These are intentional sleep-and-wait processes, not stuck jobs.

## 3. How To Inspect Without Restarting Anything

Run:

```bash
ssh haiyi-b300 '
  P=/data/yuli/projects/ACL_SeaHaze
  for f in s10_m_r1 s10_27b_r1 s10_t_natural_after_27b s10_t_ledger_after_natural; do
    p="$P/logs/$f.pid"
    if [ -f "$p" ]; then
      pid=$(cat "$p")
      printf "%s pid=%s " "$f" "$pid"
      ps -p "$pid" -o etime=,stat=,args= || true
    fi
  done
  wc -l "$P/runs/s10/m-r1/rules.jsonl" \
        "$P/runs/s10/p-27b-r1/rules.jsonl" 2>/dev/null || true
  tail -n 5 "$P/logs/s10_m_r1.log"
  tail -n 5 "$P/logs/s10_27b_r1.log"
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits
'
```

Rules:

- If a PID is alive, do not launch another copy.
- If a PID died, inspect its log and exact output line count before resuming.
- `scripts/s10_run.py` resumes from per-question JSONL output. Re-running the
  same launcher skips completed base IDs.
- Do not delete partial JSONL files to force a restart.
- Do not stop another GPU tenant. Project-only PIDs are in the files above.

## 4. B300 Environment

SSH:

```bash
ssh haiyi-b300
```

Main environment:

```bash
source /data/yuli/code/ACL_SeaHaze/scripts/b300_env.sh
export PYTHONPATH="$CODE_ROOT/src"
```

This sets GPU1, project roots, CUDA/cache settings, and activates:

`/data/yuli/envs/acl-seahaze`

Qwen3.8-27B uses:

`/data/yuli/envs/vllm`

Important environment facts:

- 27B weights: `/data/models/Qwen/Qwen3.8-27B`
- 8B weights:
  `/data/yuli/models/qwen3-8b/b968826d9c46dd6066d109eabc6255188de91218`
- Qwen3.5 is a hybrid linear-attention model. Hybrid cache initialization was
  fixed in commit `b8ede43` by using
  `DynamicCache(config=model.config)`.
- `/data/yuli/envs/vllm` has `flash-linear-attention==0.6.0` and
  `fla-core==0.6.0` installed.
- `causal_conv1d` is still not installed. Transformers uses the correct but
  slower reference implementation. Do not compile it while a run is active.
- Use SDPA. Do not install or switch to `flash-attn`.
- Keep host cgroup `anon` below 200 GB.
- Do not compute SHA-256 for large datasets, weights, or run outputs.

## 5. Code Synchronization

Local to B300 is always a git bundle:

```bash
cd /Users/yuli/Desktop/Research/projects/ACL_SeaHaze
git bundle create /tmp/acl-seahaze.bundle main
scp /tmp/acl-seahaze.bundle haiyi-b300:/tmp/acl-seahaze.bundle
ssh haiyi-b300 '
  git -C /data/yuli/code/ACL_SeaHaze fetch /tmp/acl-seahaze.bundle main
  git -C /data/yuli/code/ACL_SeaHaze merge --ff-only FETCH_HEAD
  git -C /data/yuli/code/ACL_SeaHaze rev-parse HEAD
'
```

Never clone the project for synchronization. Do not use the retired local
macOS path.

## 6. Supplement 10 Status

Source of requirements:

`/Users/yuli/.codex/attachments/94588734-3db0-4aa0-aff3-995738a90b9a/已粘贴的文本.txt`

The user selected the efficient scope: skip Mistral and report it as
`NOT_USED`. Qwen3.8-27B is still required.

### Completed

- Stage U rules, LME oracle, LME distractor, and PIPPA raw scoring.
- Stage U rules analysis at `55` effective bases and `165` paraphrase points.
- U1: `FAIL`.
- U2 fallback `amp|det|1.0`: `FAIL` on both histories.
- U3: `NOT_APPLICABLE_U1_FAIL`, with descriptive fallback comparison.
- U analysis v2:
  `runs/s10/analysis/u_rules_paraphrase_v2.json`
- Stage M questions: `360`.
- T-5.2 role-natural question construction: `60`, with hold/modify/withdraw
  each `20`; the 40 update segments have zero adjacent OOC acknowledgements.
- T-5.1 ledger builder is implemented but has not run yet.

Key commits after the migration:

```text
fb6fc63 Add efficient S10 27B stage P launcher
b8ede43 Initialize hybrid attention caches from model config
8d02762 Add S10 stage M launcher
54814b6 Report stage U fallback analyses
6f0e22d Chain 27B stage P after complete stage M
03a3019 Build role-natural stage T questions
09f74ef Fix role-natural update field
915e178 Preserve hold questions in stage T build
f969699 Replace frozen messages in stage T build
5d25439 Chain stage T natural-phrasing run
8160e82 Build resumable stage T memory ledgers
04c9923 Chain stage T ledger analysis
401b712 Wait on standalone 27B queue
```

### Running

- Stage M inference and detector.
- 27B Stage P rules, followed by LME oracle and LME distractor.
- T-5.2 and T-5.1 wait behind the current 27B process.

### Still To Do

1. Implement and run CPU-only stage M analysis:
   per-cell errors, method comparisons, `log(1+k)` slopes and intervals.
2. Implement stage U section 2.4 generation check:
   combined-logit greedy generation, phrase classification, full-model
   log-likelihood, and repeated 3-gram share.
3. Implement Qwen3-8B thinking mode for stage P section 4.3:
   up to 1024 thought tokens, score after thought, report whether the update is
   mentioned. Run on rules original triggers and LME oracle only.
4. Verify T-5.2 and T-5.1 outputs after their automatic chain completes.
5. Build the final short Summary required by Supplement 10 section 9.
6. Optional attention weighting section 6 remains `NOT_RUN`; do it only if all
   required work is complete and GPU time remains.

Do not run Mistral. Final output must say the second model family is `NOT_USED`
by user scope.

## 7. Key Paths

```text
Project data:
/data/yuli/projects/ACL_SeaHaze

Stage U rules:
runs/s10/u-r1/

Stage U knowledge update and PIPPA:
runs/s10/u-ku-r1/

Stage U analyses:
runs/s10/analysis/

Stage P 27B:
runs/s10/p-27b-r1/

Stage M:
runs/s10/m-r1/

T-5.2 output:
runs/s10/t-natural-r1/

T-5.1 ledger build:
runs/s10/t-ledger-build-r1/

T-5.1 full-history scoring:
runs/s10/t-ledger-full-r1/

T-5.1 last-8 scoring:
runs/s10/t-ledger-last8-r1/
```

## 8. Validation

Local:

```bash
cd /Users/yuli/Desktop/Research/projects/ACL_SeaHaze
.venv/bin/ruff check src scripts tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
```

Last verified baseline before the late experiment-only script edits:
`27 passed, 1 skipped`; Ruff clean. Re-run after any code change.

For shell launchers:

```bash
bash -n scripts/run_s10_27b.sh
bash -n scripts/run_s10_m.sh
bash -n scripts/run_s10_t_natural.sh
bash -n scripts/run_s10_t_ledger.sh
```

## 9. Safety And Reporting

- Preserve existing untracked files and run outputs.
- Do not use `git reset --hard`, `git checkout --`, stash, or force-push.
- Do not delete results, weights, logs, caches, or PID files to "clean up".
- Do not expose PIPPA generated text in summaries.
- Record the local and B300 commit IDs in result notes.
- Stop only project-owned PIDs if a process is proven broken.
- Never kill DeepSeek or other tenant processes.

## 10. Copy-Paste Prompt For OpenCode

```text
You are taking over an in-progress ACL_SeaHaze research run. Work in Chinese
for user-facing updates. First read the complete file:

/Users/yuli/Desktop/Research/projects/ACL_SeaHaze/OPENCODE_HANDOFF_20261125.md

Use /Users/yuli/Desktop/Research/projects/ACL_SeaHaze as the only local working
directory. Never use /Users/yuli/Documents/ChatGPT/ACL_SeaHaze. Preserve the
untracked PLANNER_STATUS.md, all run outputs, logs, PID files, and partial JSONL
files. Make one separate local commit per code fix and do not push.

The B300 code root is /data/yuli/code/ACL_SeaHaze and the project data root is
/data/yuli/projects/ACL_SeaHaze. Connect with `ssh haiyi-b300`. Use GPU1 only:
GPU-95f7bed8-be93-501d-b266-59504ed186d8. Never stop, modify, or launch on
GPU0, and never kill /data/deepseek-v41-1017 or other tenant processes. The user
has authorized GPU1 work even if GPU0 occupancy changes. Prefer concurrent work
when GPU1 has safe memory headroom; otherwise keep one heavy job at a time.

Immediately inspect the PIDs, logs, and JSONL counts listed in the handoff.
Stage M and Qwen3.8-27B Stage P may already be running. If a listed PID is
alive, DO NOT start another copy. The T-5.2 and T-5.1 sleep processes are
intentional waiters. If a process died, diagnose its log and resume the same
launcher so s10_run.py skips completed rows.

Continue this scope:
1. Monitor M and 27B; fix real errors with focused commits and sync them to
   B300 using git bundles.
2. After M completes, implement and run CPU-only stage M analysis: per-cell
   errors for full/AMP/SUB/BOTH, ideal/det locations, and regression of error
   rate on log(1+k) with grouped-bootstrap intervals.
3. Implement and run the Supplement 10 section 2.4 generation check using
   combined logits, 48 greedy tokens, phrase classification, full-model
   per-token log-likelihood, and repeated 3-gram share.
4. Implement and run Qwen3-8B thinking mode for section 4.3 on rules original
   triggers and LME oracle only.
5. Verify the automatically produced T-5.2 and T-5.1 outputs, including ledger
   copy accuracy.
6. Skip Mistral by user decision and report it as NOT_USED.
7. Produce the final short Supplement 10 Summary with U1/U2/U3, 27B strength,
   method comparison, M slopes, detector precision/recall, T results, local and
   B300 commit IDs, and explicit NOT_RUN/NOT_USED items.

Before any local/B300 code sync, use git bundle. Before any long run, record
PID, GPU UUID, log path, output path, and commit. Keep cgroup anon below 200 GB.
Use SDPA, never change SSH/auth/system Python/CUDA, never print credentials, and
never expose PIPPA generated text. Do not stop at a plan: inspect the current
processes, continue the queued work, and verify actual outputs.
```
