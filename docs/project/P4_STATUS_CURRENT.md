# P4 status

Updated: 2026-12-09, final checkpoint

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
- Done: F3 Gemma/Mistral explicit/ledger transfer. The final pair table is in
  `docs/project/P4_F3_20261209.md`.
- Done: F4 corrected v2 invariance set (100 items) and all three model runs.
  Its table is in `docs/project/P4_F4_20261209.md`.
- Done: downloaded all 152 Roleplay-Forums parquet files (19.6 GiB).
- Done: C5 Roleplay-Forums expansion: 465,812 threads; 268,328 one-on-one
  threads; 122,947 have at least 30 messages; 84,262 of those are in the
  3K-32K token window; adult metadata markers cover 41,970.
- C5 mixed-schema failures were fixed in commits `52914ae` and `ad1413f`; all
  downloaded data was preserved.
- Done: v1 same-run control table, 489/489 items and 9,291/9,291 rows.
  The first launch failed because it used the system Python without torch;
  commit `c0b42d2` switched it to the project runtime without deleting rows.
  Shard 0 later hit OOM and was restarted after shard 2 freed memory; existing
  rows were preserved.
- Done: v1 report and v1-v2 descriptive comparison:
  `docs/project/P4_MAIN_TABLE_V1_20261209.md` and
  `docs/project/P4_V1_V2_20261209.md`.
- Done: given-position comparison, 9 conditions and 489 items. Shard 2 was
  restarted once after an OOM; existing rows were preserved. The aggregate
  table is `docs/project/P4_GIVEN_COMPARE_20261209.md`.
- Done: J1 threshold sweep at -2/-1/0/+1 with none and v4-auto anchors,
  489 items and 4,401 rows. The trade-off table is
  `docs/project/P4_J1_SWEEP_20261209.md`.
- Done: CPU reports for v1/v2, F2b by type and operation, main-table
  cross-use/composite and paired intervals.
- Done: final P4 report:
  `docs/project/P4_FINAL_REPORT_20261209.md`.
- P4 is complete. No further main-table conditions will be added.
- GPU1: idle at the latest check; no additional main-table conditions will be
  added.
- Queued after v1: given-position method comparison (9 conditions, 489
  items, 3 shards), then J1 threshold sweep at -2/-1/0/+1 with none and
  v4-auto anchors.
- Disk `/data`: 13% used.
- Freeze: 2026-12-09 20:00 Sydney; report complete prefix if unfinished.
- API: no calls.

