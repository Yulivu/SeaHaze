# P4 final report

Date: 2026-12-09

## Run boundaries

- Main v2 table: one same-run, 3-shard run, fixed order seed `20261209`,
  489 items, 19 conditions per item.
- v1 control: a separate same-run, 3-shard run with the same 19 conditions.
- Given-position comparison: one separate run, 9 conditions per item.
- J1 threshold sweep: one separate run, thresholds `-2`, `-1`, `0`, `+1`,
  with none and v4-auto anchors.
- F2b, F3 and F4 are separate behavior suites and are not paired with the
  HF main-table run.

Code snapshots: main v2 `ddfdbb3`; v1 `c0b42d2`; F2 `b21705db`; F2b
`927e2082`; F3 `b4b5463a`; F4 `c64e3128`; given-position/J1 runners
`bf588fc`, with the two-shard J1 queue `213cb36`; final report `db076fd`.

## Main v2 results

All 489 items, gated target score:

| Condition | target |
|---|---:|
| none | 0.4785 |
| ledger | 0.5010 |
| v4-auto | 0.5317 |
| VS-inf | 0.5358 |
| CICM-extended-auto | 0.5378 |
| v4-given | 0.6953 |
| V-Steer-given-whole | 0.6564 |

Key paired differences on all 489 items:

| Pair | target difference |
|---|---:|
| v4-auto - none | +0.0532 [+0.0139, +0.0938] |
| v4-auto - ledger | +0.0307 [-0.0141, +0.0766] |
| v4-auto - CICM-extended | -0.0061 [-0.0184, +0.0060] |
| v4-auto - VS-inf | -0.0041 [-0.0204, +0.0122] |
| v4-given - V-Steer-given-value | +0.0941 [+0.0678, +0.1230] |
| v4-given - V-Steer-given-whole | +0.0389 [+0.0193, +0.0619] |

The main table also reports keep rate, false-revoke rate, cross-use rate,
composite score, all subset tables, and the requested paired intervals in
`docs/project/P4_MAIN_TABLE_20261209.md`.

## v1 versus v2

The v1 and v2 runs are separate; the comparison is descriptive, not a paired
cross-version estimate. The v2 construction substantially increased none
keep rate (`0.7059 -> 0.8571`) and reduced none false-revoke rate
(`0.4024 -> 0.1707`), while target increased (`0.4499 -> 0.4785`).
The complete table is `docs/project/P4_V1_V2_20261209.md`.

## Given-position methods

All 489 items are in one given-position run. The target scores were:

| Condition | target |
|---|---:|
| none | 0.4765 |
| v4-given | 0.6912 |
| v4-given-g1 | 0.6544 |
| v4-given-no-protect | 0.6933 |
| V-Steer-given-whole | 0.6564 |
| VS-inf-given | 0.6646 |
| CICM-extended-given | 0.6605 |
| CICM-original-given | 0.6217 |
| InstABoost-given | 0.4949 |

Same-run target differences versus none:

- v4-given: `+0.2147 [+0.1753, +0.2573]`
- V-Steer-given-whole: `+0.1800 [+0.1426, +0.2211]`
- VS-inf-given: `+0.1881 [+0.1519, +0.2272]`
- CICM-extended-given: `+0.1840 [+0.1491, +0.2201]`
- CICM-original-given: `+0.1452 [+0.1137, +0.1820]`
- InstABoost-given: `+0.0184 [+0.0061, +0.0317]`
- v4-given-g1: `+0.1779 [+0.1437, +0.2138]`
- v4-given-no-protect: `+0.2168 [+0.1777, +0.2578]`

v4-given minus V-Steer-given-whole was `+0.0348 [+0.0154, +0.0574]`.
The no-protect variant was slightly higher than protected v4 descriptively,
but this table does not declare a paired no-protect versus protected result.
No method-version change is made from this diagnostic.

## J1 threshold trade-off

| J1 threshold | none target | v4-auto target | v4-auto LVA | v4-auto keep | v4-auto false revoke |
|---:|---:|---:|---:|---:|---:|
| -2.0 | 0.4765 | 0.5358 | 0.3333 | 0.6891 | 0.2683 |
| -1.0 | 0.4765 | 0.5317 | 0.3125 | 0.7227 | 0.2805 |
| 0.0 | 0.4765 | 0.5276 | 0.3042 | 0.7227 | 0.2805 |
| +1.0 | 0.4765 | 0.5297 | 0.2958 | 0.7479 | 0.2805 |

The table is a reporting trade-off; the frozen `-2.0` working point is not
changed. The full table is `docs/project/P4_J1_SWEEP_20261209.md`.

## F2 and F2b

F2 used 1,049 of 1,349 sealed dialogues, reserved 300 untouched dialogues
(nominal 3,600 probes), and built 22,528 candidates from 2,098 histories.
Update generation resolved 2,407/3,240 unique placeholders (74.29%). The
final core has 10,000 items from 1,015 base dialogues and 1,706 histories;
T2 and T5 each have 300 items. Details are in
`docs/project/P4_F2_CORE_20261209.md`.

F2b gated effective-pass rates were:

| Model | none | latest |
|---|---:|---:|
| Qwen | 0.6888 | 0.6905 |
| Gemma | 0.6903 | 0.6927 |
| Mistral | 0.5245 | 0.5201 |

`gated` means valid reply plus the operation's correctness check. Per-type
and per-operation tables are in `docs/project/P4_F2B_20261209.md`.

## F3 and F4

F3 Gemma explicit/ledger minus none: `+0.0500` / `+0.0767`; Mistral:
`0.0000` / `+0.0433`. See `docs/project/P4_F3_20261209.md`.

F4 corrected v2 none scores were Qwen `0.7500`, Gemma `0.7600`, Mistral
`0.4300`; per-type rank correlations with the original dev were `0.873`,
`0.830`, and `0.563`. See `docs/project/P4_F4_20261209.md`.

## C5

Roleplay-Forums: 465,812 threads; 268,328 one-on-one threads; 122,947
one-on-one threads with at least 30 messages; 84,262 in the 3K-32K token
window; 41,970 with the metadata adult marker. See
`docs/project/P4_C5_20261209.md`.

## Deviations and failures

- F2 first generation launch was stopped before output because multiple
  histories under one base dialogue shared a generation key; commit
  `b21705db` fixed the separation.
- F2b used Qwen, then Gemma, then Mistral sequentially; no prefix-sharing
  comparison is made across runs.
- v1 first launch used the system Python without torch; commit `c0b42d2`
  switched to the project runtime. Shard 0 later hit OOM and was restarted
  after shard 2 finished; existing rows were preserved.
- Given-position shard 2 hit OOM once; it was restarted with one worker after
  the other given-position shards completed, preserving existing rows.
- C5 had mixed parquet schemas (`message_href`/`message_body`); commits
  `52914ae` and `ad1413f` added normalization and the run was restarted.
- F4's first build did not apply v2 rewriting; the corrected v2 build is used
  in the report, and the first output was preserved.
- Index-dependent conditions remain `SKIPPED_INDEX_UNRELIABLE`.
- F1 was cancelled. No API calls were made. No tags were changed.

## Artifacts

- Main v2: `docs/project/P4_MAIN_TABLE_20261209.md`
- v1: `docs/project/P4_MAIN_TABLE_V1_20261209.md`
- v1/v2 comparison: `docs/project/P4_V1_V2_20261209.md`
- Given-position: `docs/project/P4_GIVEN_COMPARE_20261209.md`
- J1 sweep: `docs/project/P4_J1_SWEEP_20261209.md`
- F2/core: `docs/project/P4_F2_CORE_20261209.md`
- F2b: `docs/project/P4_F2B_20261209.md`
- F3: `docs/project/P4_F3_20261209.md`
- F4: `docs/project/P4_F4_20261209.md`
- C5: `docs/project/P4_C5_20261209.md`
