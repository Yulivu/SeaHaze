# P5 status

Updated: 2026-12-09, handoff checkpoint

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

- P5 B D-1 detection on the 600-item core sample using GPU1: J1 scoring is at
  complete at `58,296/58,296` pairs; automatic-span capture is at `70/600`.
- After detection: Qwen ledger construction, then the 8-condition HF
  reproduction run with two item shards.
- Queued after B: P5 core base-rate screen and Qwen/Gemma judge consistency
  checks. Both are implemented but not run yet.

## Next

- Score B, compare with dev, then package/demo validation and forum cleaning.
- Snapshot cutoff is Sydney Thursday 07:00; report cutoff is Thursday 09:00.

## GPU1

- D-1 detection active; latest sample was 43% utilization and
  `114,206/275,040 MiB`.
- No GPU0 checks or actions.

## Disk

- `/data` remains below the P5 stop threshold.
