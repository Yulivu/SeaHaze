# P5 status

Updated: 2026-12-09 07:15 UTC, live ledger checkpoint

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
- Qwen ledger construction is running on GPU1 for the 600 items. No traceback,
  OOM, or new GPU process has been observed.
- The 8-condition HF reproduction is queued behind ledger with two item
  shards.
- Queued after B: P5 core base-rate screen and Qwen/Gemma judge consistency
  checks. Both are implemented but not run yet.
- A CPU-only scoring wrapper is waiting for both HF shards and will write the
  aggregate P5 B table without exposing private text.

## Next

- Score B, compare with dev, then package/demo validation and forum cleaning.
- Snapshot cutoff is Sydney Thursday 07:00; report cutoff is Thursday 09:00.

## GPU1

- Ledger construction active; latest sample was 45% utilization and
  `215,402/275,040 MiB`.
- No GPU0 checks or actions.

## Disk

- `/data` remains below the P5 stop threshold.
