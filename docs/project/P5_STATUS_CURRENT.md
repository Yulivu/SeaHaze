# P5 status

Updated: 2026-12-09 10:53 UTC, P5 checks complete

## Done

- Core composition table: 10,000 items, 502 nonzero composition cells.
- Core checks: base-rate screen not run; judge consistency check not run.
- F2b type/operation split and metric definition are in
  `docs/project/P4_F2B_20261209.md`.
- API demo re-score with the current validity gate is in
  `docs/project/P5_DEMO_GATE_20261209.md`.
- C5 denominator note is in `docs/project/P5_C5_DENOMINATOR_20261209.md`.
- P5 B sample: 600 items from 440 base dialogues, seed `20261209`.
- API demo re-score under the current gate: API none/latest `0.4250/0.4600`;
  Qwen `0.4050/0.4400`, Gemma `0.4350/0.4650`, Mistral `0.3100/0.3050` on
  the same 200 demo items.

## Running

- P5 B D-1 detection is complete on the 600-item core sample using GPU1:
  `58,296/58,296` J1 pairs, 600 detection rows, and 599 automatic-span records
  for the 600 items. One item has no captured automatic span.
- Detection aggregate metrics: exact changed pair `47/196`; changed update
  message hit `59/196`; keep items with any false detection `94/115`; mention
  items with any false detection `77/99`.
- Qwen ledger construction completed on GPU1 for the 600 items. All 600 ledger
  answer rows have status `ok`. The ledger builder made 30,048 update calls and
  recorded 20,085 parse failures; 9,963 updates parsed successfully. The
  frozen ledger method was retained and not retuned.
- The 8-condition HF reproduction completed in two item shards:
  `600/600` items and `4,800/4,800` rows. No traceback, OOM, or shard restart
  occurred.
- Aggregate P5 B target scores: none `0.6117`, latest `0.6183`,
  ledger `0.6083`, v4-auto `0.6300`, CICM-extended-auto `0.6100`,
  VS-inf `0.6250`, v4-given `0.7100`, and random control `0.5933`.
- The same-run v4-auto minus none difference is
  `+0.0183 [-0.0098, +0.0486]` on all items and
  `+0.0400 [0.0000, +0.0831]` on the measurable-v2 subset.
- The aggregate B table is `docs/project/P5_B_TABLE_20261209.md`.
- Forum cleaning pilot completed on one one-on-one shard: 2,921 threads,
  2,529 one-on-one threads, 802 with at least 30 messages, and 17 cleaned
  private dialogues retained after conservative filtering and token checks.
  The aggregate funnel is in
  `docs/project/P5_FORUM_CLEAN_PILOT_20261209.md`.
- Clean-directory demo validation passed from a fresh Git bundle: all eight
  API/Qwen/Gemma/Mistral none/latest aggregate values matched the delivered
  report, and twelve targeted tests passed. Details are in
  `docs/project/P5_DEMO_VALIDATION_20261209.md`.
- Pre-run audit found the historical judge helper defaulted to positive-score
  classification and skipped L0/twin rows. P5 now explicitly judges all
  3,751 generated update/mention items at threshold `-2.0`; historical defaults
  remain unchanged for old runs.
- P5 core checks completed. The base-rate screen used 1,028 probes and flagged
  17 type-operation cells covering 3,766/10,000 items (37.66%).
- Qwen and Gemma judged all 3,751 generated updates/mentions at threshold
  `-2.0`. Pairwise agreement is 3,505/3,751 (93.44%), Fleiss kappa is 0.8686,
  and 246 items are disputed (2.46% of the full core).
- After reported-but-unremoved base-rate flags and judge disputes, 6,137/10,000
  items pass the checks (61.37%). The complete aggregate is in
  `docs/project/P5_CORE_CHECKS_20261209.md`.
- Final aggregate report is `docs/project/P5_FINAL_REPORT_20261209.md`.
- Clean reproduction package built and verified: 67,460,274 archive bytes,
  5,473 files, 5,473 manifest rows, zero cache directories, demo 8/8, and
  fourteen targeted tests. Details are in
  `docs/project/P5_PACKAGE_VALIDATION_20261209.md`.
- P5 addendum completed: ledger parse failures fell from 20,085/30,048 to
  54/30,048; design-invalid rows are excluded; T3/T4/T6 base rates were rerun
  on original histories; and the design-valid same-run reproduction completed
  376/376 items. The authoritative addendum is
  `docs/project/P5_ADDENDUM_AUDIT_20261209.md`.
- Addendum package completed and validated: 119,782,868 archive bytes, 8,523
  files/config rows, zero cache directories, demo 8/8, and 18/18 targeted
  tests. The largest-file inventory is
  `docs/project/P5_PACKAGE_INVENTORY_20261209.md`.

## Next

- Score B, compare with dev, then package/demo validation and forum cleaning.
- Snapshot cutoff is Sydney Thursday 07:00; report cutoff is Thursday 09:00.

## GPU1

- P5 GPU work is complete; GPU1 is idle except for the pre-existing unrelated
  project process. The P5 HF, ledger, judge, and base-rate processes exited
  cleanly.
- No GPU0 checks or actions.

## Disk

- `/data` remains below the P5 stop threshold.
