# P4 status

Updated: 2026-12-09, tenth timed checkpoint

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
- Done: F2 ambiguous-update generation with vLLM on GPU1. The first launch
  was stopped before writing outputs after finding a history-key collision;
  commit `b21705db` fixed the separation. The restarted run resolved
  2,407/3,240 unique placeholders and retained 17,681 items.
- Done: finalized a 10,000-item ReSet-core v2 from 1,015 base dialogues and
  1,706 history units. T2 and T5 are 300 items each; all T3/T4/T6 histories
  use v2 rewriting.
- Done: F2b Qwen none/latest, 20,000 generated jobs. Status counts are
  19,940 ok, 51 empty and 9 refusal; scoring is complete.
- Running: stable F2b queue on GPU1. Gemma has completed about 7,558/20,000
  generated jobs; Mistral follows.
- Model settings: each model runs none/latest with batch size 1, greedy
  decoding and up to 64 generated tokens.
- Queued: F3 starts automatically when F2b exits. It reuses the saved Qwen
  ledger messages and runs none, explicit and ledger with Gemma and Mistral on
  the 300-item S6b subset.
- Done: built the F4 invariance set: 100 items from 200 source dialogues and
  75 distinct base dialogues, balanced to 12-13 items per type.
- Queued: F4 starts after F3.
- Done: downloaded all 152 Roleplay-Forums parquet files (19.6 GiB).
- Running in parallel on CPU: expanded C5 statistics. The first counting pass
  is processing the 152 files; the first mixed-schema failure was fixed in
  commit `52914ae` and the run was restarted without deleting data.
- Next: F2b/F3/F4 completion tables and C5.
- GPU1: 100% utilization; 166,896/275,040 MiB.
- Disk `/data`: 12% used.
- Freeze: 2026-12-09 20:00 Sydney; report complete prefix if unfinished.
- API: no calls.

