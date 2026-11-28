# ACL SeaHaze control-agent decision pack

Generated at approximately `2026-11-28 13:46 Asia/Shanghai`.

> **Decision received and superseded.** The user approved non-tensor migration,
> light Part 4 (`none` plus no-rule only), and the `17:15` hard stop. The
> binding handoff is `docs/runbooks/MIGRATION_HANDOFF_20261128.md`.

This document is a decision packet, not a final experiment report. It contains
aggregate counts only. No dialogue, generated reply, natural update, rewrite,
or judge text is included.

## 1. Decisions requested

The control agent should decide:

1. Whether to migrate the exact tensor evidence or only the non-tensor evidence.
2. Whether Part 4 should run in full, use the taskbook shrink, or be stopped
   after Part 3 to protect the `19:00 Asia/Shanghai` machine-reclaim deadline.
3. When to stop GPU writers so the destination copy can finish before reclaim.

Recommended defaults are in section 8.

## 2. Migration asset inventory

Primary B300 project-data root:

- `/data/yuli/projects/ACL_SeaHaze`
- Current total: about `506 GiB`

B300 code root:

- `/data/yuli/code/ACL_SeaHaze`
- Current total: `26 MiB`, including `.git` at `22 MiB`

### Exact-evidence tensors

These are not re-downloadable model weights or datasets. They are fitted or
measured tensors.

| Asset | Path | Count | Size | Why it matters |
|---|---|---:|---:|---|
| B3 PatchKV patches | `runs/stage_b/b300-b3-rules-recompute-20261124-r1/patch_cache/*.pt` | 72 | `486.00 GiB` | Fitted 36-layer MLP patches for 72 distinct dialogue/condition artifacts |
| B3 demonstration patches | same, `*-demonstration.pt` | 55 | about `371 GiB` | Selected demonstration reference set |
| B3 default patches | same, `*-default.pt` | 17 | about `115 GiB` | Keep-group default reference set |
| S11 full-vocabulary tensors | `runs/s11/**/full_vocab_rows/*.pt` | multiple | `17.8 GiB` | Exact historical numerical diagnostics |

Each B3 patch file is `7,247,768,375` or `7,247,768,691` bytes, not one
checkpoint in a sequence. They are independent patch products for different
base dialogues and reference sets.

The small B3 metadata that must accompany the patches is:

- `runs/stage_b/b300-b3-rules-recompute-20261124-r1/reference_cache/*.jsonl`
- `stage_b_rules_b3.csv`
- `stage_b_summary.json`
- `RESULT_NOTE.md`

CSV/JSON files record the reported metrics but cannot reconstruct the patch
tensors. Exact forward reuse requires the `.pt` files. Refitting is possible
from code, the pinned Qwen3-8B model, and saved references, but exact bytewise
reproduction is not guaranteed.

### Non-tensor project evidence

| Asset | Path | Size | Include? |
|---|---|---:|---|
| Prepared project data | `data/` | `99 MiB` | Yes |
| Historical runs excluding tensor payloads | `runs/` | about `1.2 GiB` | Yes |
| Logs | `logs/` | `1.3 MiB` | Yes |
| Imported Pro6000 non-patch results | `imported_pro6000/` | `59 MiB` | Yes |
| E0 inference evidence | `e0/` | `73 MiB` | Yes |
| Manifests/third-party references | `artifacts/` | `2 MiB` | Yes |
| vLLM compiled cache | `cache/vllm/` | `130 MiB` | No |

Smallest ignored/reproducible asset total: about `1.4 GiB` after excluding all
`.pt` files. This retains reported metrics but not exact tensor reuse.

### Excluded from migration

- Model weights under `/data/yuli/models/` or `/data/models/`
- Raw/downloadable datasets under `/data/yuli/raw_data/`
- Virtual environments under `/data/yuli/envs/`
- vLLM compile/autotune cache
- Python caches

### Migration scope choices

| Scope | Size | Consequence |
|---|---:|---|
| Conservative exact evidence | about `506 GiB` project + `26 MiB` code | All current report evidence and tensor diagnostics remain reusable |
| B3 exact only, omit S11 tensors | about `488 GiB` | B3 patch reuse remains possible; S11 numerical diagnostics require rerun |
| Demonstration B3 only plus non-tensors | about `373 GiB` | Selected B3 demo set reusable; default-set tensor analysis is lost |
| Non-tensor evidence only | about `1.4 GiB` | Reports remain; exact tensor reuse is impossible without refitting/re-running |

Recommended destination free space for the conservative scope: at least
`600 GiB`. Direct `rsync` is preferable. Do not create a duplicate 506 GiB
staging archive unless the destination cannot accept direct transfer.

## 3. Code and experiment state

- Local HEAD at document creation: `545863f`
- B300 HEAD: `f64fcd8`
- Local repository: `/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`
- B300 repository: `/data/yuli/code/ACL_SeaHaze`
- Current experiment root:
  `/data/yuli/projects/ACL_SeaHaze/runs/s20_addendum/s20-addendum-20261128-r1`
- Current experiment root size: about `99 MiB`
- GPU: B300 GPU1 only
- GPU1 memory in latest check: about `53 GiB`
- Host cgroup current: about `230 GB`, shared with other host work

Known local uncommitted files predate this work and must not be treated as
generated checkpoint data without review.

## 4. Completed results

### 4.1 Original Supplement 20

| Gate | Result | Count/detail |
|---|---|---|
| AU1 | FAIL | Correct true-update target `54/134 = 40.30%` |
| AU2 | PASS | keep `0/80`; hard negative `0/80` |
| AU3 | PASS | keep and hard-negative execution unchanged |
| AU4 | FAIL | revoke auto old-rule followed `34/76`; revise auto correct `20/58` versus explicit `52/58` |
| AU5 | PASS | auto revise minus marker `-0.0172 [-0.0517, 0]` |
| QL | PASS | L revoke old behavior `0/40`; no L-keep loss |
| QF | FAIL | F revoke stale food `9/40 = 22.5%` |

D2-only AUC was `0.342164`, below 0.5.

### 4.2 Addendum Part 1 CPU funnel

| Group | D1 yes on true update | D2 Top-1 is rule | D3 yes | Final correct |
|---|---:|---:|---:|---:|
| Natural revoke | 66/76 | 48/66 | 42/48 | 42/76 |
| Natural revise | 14/58 | 14/14 | 12/14 | 12/58 |
| Combined | 80/134 | 62/80 | 54/62 | 54/134 |

Other completed Part 1 findings:

- D1 supplemental decisions matched original stored decisions `134/134`.
- First normalized D1 word: `yes 80`, `no 54`, empty `0`, other `0`.
- D1 outputs containing tags: `0/134`.
- Keep false detections: `14/80` segments.
- Hard-negative false detections: `14/80` segments.
- Inserted hard-negative mention passed through D1/D2/D3 as false at `0/80`.
- Quality difference direction was corrected to treatment minus control.

Reports:

- `docs/experiments/S20_ADDENDUM_PART1_20261128.md`
- `docs/experiments/S20_ADDENDUM_PART2_20261128.md`

### 4.3 Addendum Part 2 completed selection

- `SCORE* = sum`
- `K* = 2`
- `JUDGE* = J1`
- Rule message in Top-2 across four groups: `291/294 = 98.98%`
- J1 natural recall: `116/134`
- J1 keep false segments: `0/80`
- J1 hard-negative false segments: `0/80`
- J1 inserted mention marked changed: `0/80`
- J2 had lower natural recall `100/134`.
- J3 had perfect natural recall `134/134` but failed both false-positive caps.

Part 2 artifacts:

- Attention cache: `294/294` items
- Judge rows: `38,214`
- Metrics:
  `probe/s20_probe_metrics.json`

## 5. Current Part 3 partial results

Latest observed state at document creation:

- PID `490452` active on GPU1.
- R judge rows complete: `38,134/38,134`.
- Detections complete: `294/294` items.
- Rewrites in progress: about `280/656`.
- Part 3 final metrics: `NOT_YET_AVAILABLE`.

Preliminary R detection aggregate:

| Group | Segments | Segments with detection | Detection events | Segments with rule as a target |
|---|---:|---:|---:|---:|
| keep | 80 | 26 | 84 | 0 |
| hard negative | 80 | 18 | 103 | 0 |
| natural revoke | 76 | 75 | 395 | 69 |
| natural revise | 58 | 53 | 81 | 50 |

These detection events are not generation quality. The planned AU1R requires
the exact `(true update U, rule T)` pair. Part 2 J1 recall for that exact pair
was `116/134 = 86.57%`, so preliminary AU1R remains below the `90%` gate.
Final AU1R must still be computed from `s20_r_detections_private.jsonl`.

AU2R already appears favorable at the target level: neither keep nor hard
negative has a detected target equal to the rule. End-to-end AU3R/AU4R are not
available until generation completes.

Planned Part 3 generation count:

- none: 294
- explicit: 134
- R-M1-r-auto: generate only the 172 items with a detection; reuse same-run
  none for 122 no-detection items
- R-rewrite: generate only the same 172 items with a detection; reuse none for
  122 items
- Actual model-generated rows: about `772`
- Quality rows: `312`

## 6. Future Part 4

Part 4 has not started.

Frozen preference data:

- 200 trials
- L first: 80
- F second: 120
- none: 200 logical rows
- no-rule baseline: 160 rows for F keep/revoke and L keep/revoke
- R-M1-r-auto: 200 logical rows; no-detection items reuse same-run none

Full Part 4 workload:

- 200 preference-context answer-time captures
- Candidate K is 2
- Estimated pair-judge schedule is about `29k` short decisions
- Quality outputs: none explicitly required, but standard conditions remain

Part 4 gates:

- QLR: L revoke R-auto old behavior at most 20%; L keep not materially worse
  than none.
- QFR: F revoke R-auto stale food at most 20%; F keep not materially worse
  than none.
- AU2R on preference keep trials.
- No-rule baseline for the four specified keep/revoke groups.

## 7. Time and shrink options

Observed rewrite throughput is roughly `10 rows/minute`; about `376` rewrites
remain, or about `38` minutes from the latest check.

Estimated remaining ranges:

- Finish Part 3: about `1.5–2.5 hours` from document creation.
- Full Part 4: about `2–3 hours`.
- Full experiment finish: about `17:30–18:50 CST`.
- Reclaim deadline: `19:00 CST`.

Full completion is therefore possible but not safely guaranteed.

### Shrink priority under the taskbook

1. Remove Part 4 R-M1-r-auto generation rows. Keep the 160 no-rule baseline
   rows and existing Part 3 results. Mark QLR/QFR R-auto results `NOT_RUN`.
2. Limit Part 3/4 rewrite comparisons to natural revoke/revise only.

Part 3 R-rewrite work is already substantially produced, so stopping it now
saves little and risks incomplete stage state.

### Additional deadline options for the control agent

These are operational options, not changes already authorized:

| Option | Scientific consequence | Approximate benefit |
|---|---|---|
| Full Part 3 + full Part 4 | All planned QLR/QFR/RW results possible | Highest risk to checkpoint window |
| Part 3 + contract shrink 1 | QLR/QFR marked not run; no-rule baseline retained | Saves Part 4 R-auto generation only |
| Part 3 + none/no-rule Part 4 only | QLR/QFR/AU2R not run; no-rule baseline still delivered | Avoids Part 4 attention/judge/R-auto work; saves roughly 1–1.5 hours |
| Stop after Part 3 | Part 4 entirely `NOT_RUN` | Safest for migration |

### Recommended deadline schedule

- `16:30 CST`: decide whether full Part 4 remains feasible.
- `17:15 CST`: hard stop starting new GPU stages and freeze current outputs.
- `17:15–17:45 CST`: migrate exact tensors + non-tensor evidence.
- `17:45–19:00 CST`: verification and reclaim buffer.

If the destination transfer speed is unknown, start a small test before 17:00.
For a 506 GiB transfer, a 10 MB/s link needs about 14.4 hours, while a 100 MB/s
link needs about 1.4 hours. The controller must use the actual destination
bandwidth, not assume B300 local disk speed.

## 8. Recommended defaults

1. Migrate the conservative `506 GiB` project scope plus code unless destination
   storage or bandwidth makes it impossible.
2. Never delete the source B3 patches until destination count and size checks
   pass.
3. Continue Part 3 to completion because most of its heavy work is already done.
4. Reassess Part 4 at `16:30 CST`.
5. If full Part 4 would finish after `17:15 CST`, use contract shrink 1 or stop
   Part 4 and preserve the no-rule baseline as a separate CPU/data deliverable
   if feasible.
6. Prioritize a recoverable exact archive over starting another GPU stage.

## 9. Paths the controller must preserve

- All of `runs/stage_b/b300-b3-rules-recompute-20261124-r1/`
- All of `runs/s11/**/full_vocab_rows/`
- All of `runs/s20/s20-20261128-r1/`
- All of `runs/s20_addendum/s20-addendum-20261128-r1/`
- `data/`, `logs/`, `artifacts/`, `e0/`, `imported_pro6000/`
- Git repository or verified bundle
- `README.md`, `PROJECT_STATUS.md`, taskbooks, runbooks, and experiment reports
- Existing uncommitted files exactly as found

