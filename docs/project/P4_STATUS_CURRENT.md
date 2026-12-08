# P4 status

Updated: 2026-12-09, eleventh timed checkpoint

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
- Done: F2b Qwen, Gemma and Mistral, each with 10,000 none and 10,000 latest
  jobs. Qwen statuses were 19,940 ok, 51 empty and 9 refusal; Gemma was all
  20,000 ok; Mistral was 19,978 ok and 22 empty.
- Done: F2b aggregate table:
  `docs/project/P4_F2B_20261209.md`.
- Running: F3 Gemma explicit/ledger transfer on GPU1. Gemma is followed by
  Mistral automatically; F4 is queued after F3.
- Done: built the F4 invariance set: 100 items from 200 source dialogues and
  75 distinct base dialogues, balanced to 12-13 items per type.
- Queued: F4 starts after F3.
- Done: downloaded all 152 Roleplay-Forums parquet files (19.6 GiB).
- Running in parallel on CPU: expanded C5 statistics. The first pass over all
  152 files has completed; token-length counting is in progress. Mixed-schema
  failures were fixed in commits `52914ae` and `ad1413f`, and the reruns
  preserved all downloaded data.
- Next: F2b/F3/F4 completion tables and C5.
- GPU1: 100% utilization; 161,806/275,040 MiB.
- Disk `/data`: 12% used.
- Freeze: 2026-12-09 20:00 Sydney; report complete prefix if unfinished.
- API: no calls.

