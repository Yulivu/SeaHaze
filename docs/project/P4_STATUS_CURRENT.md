# P4 status

Updated: 2026-12-09, sixth timed checkpoint

- Done: B3 and Q8 CPU supplement.
- Done: final same-run runner smoke: 1 item, 19 conditions, 54.6 seconds.
- Done: final same-run main table on 489/489 items and 9,291/9,291 condition
  rows. The source snapshot is recorded in commit `ddfdbb3`; the fixed run
  order seed is `20261209`.
- Done: aggregate report with all required subsets and paired bootstrap
  intervals: `docs/project/P4_MAIN_TABLE_20261209.md`.
- Done: F2 build scanned 1,349 sealed dialogues; 1,049 were used, 300 reserved
  nominally for 3,600 untouched probes, and 22,528 candidate items were built
  from 2,098 histories.
- Running: F2 ambiguous-update generation with vLLM on GPU1. The first launch
  was stopped before writing outputs after finding a history-key collision;
  commit `b21705db` fixes the separation and the queue was restarted.
- Next: finalize 10,000-item ReSet-core, then F2b; then F4, F3 and C5.
- GPU1: model warmup for F2 generation, 116,062/275,040 MiB in the latest
  check.
- Disk `/data`: 12% used.
- Freeze: 2026-12-09 20:00 Sydney; report complete prefix if unfinished.
- API: no calls.

