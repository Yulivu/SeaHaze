# P5 status

Updated: 2026-12-09, initial execution checkpoint

## Done

- Core composition table: 10,000 items, 502 nonzero composition cells.
- Core checks: base-rate screen not run; judge consistency check not run.
- F2b type/operation split and metric definition are in
  `docs/project/P4_F2B_20261209.md`.
- API demo re-score with the current validity gate is in
  `docs/project/P5_DEMO_GATE_20261209.md`.
- C5 denominator note is in `docs/project/P5_C5_DENOMINATOR_20261209.md`.
- P5 B sample: 600 items from 440 base dialogues, seed `20261209`.

## Running

- P5 B D-1 detection on the 600-item core sample using GPU1.
- After detection: Qwen ledger construction, then the 8-condition HF
  reproduction run with two item shards.

## Next

- Score B, compare with dev, then package/demo validation and forum cleaning.
- Snapshot cutoff is Sydney Thursday 07:00; report cutoff is Thursday 09:00.

## GPU1

- D-1 detection active; latest observed utilization is GPU1-only.
- No GPU0 checks or actions.

## Disk

- `/data` remains below the P5 stop threshold.
