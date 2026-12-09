# ACL_SeaHaze P5 final report

Code snapshot: `20357a6`.

## Run boundaries

- Same-run P5 B sample: 600 items from 440 base dialogues, seed `20261209`.
- Eight conditions per item: none, latest, ledger, v4-auto, CICM-extended-auto, VS-inf, v4-given, v4-random-20261209.
- Complete B items: 600/600.
- The P4 dev comparison is descriptive across separate runs.
- No network API was called in P5 B; saved API demo rows were re-scored.

## P5 B detection

- Items: 600
- Scanned user messages: 30048
- J1 pairs: 58296
- Threshold: -2.0
- Exact changed pairs: 47/196
- Changed target-message hits: 59/196
- Keep items with any false detection: 94/115
- Mention items with any false detection: 77/99
- Exact pairs and target hits are higher-better; false detections are lower-better.

## Qwen ledger

- Answer rows: 600
- Status counts: {'ok': 600}
- Update calls: 30048
- Parsed updates: 9963/30048
- Parse failures: 20085

## P5 B same-run table

| Condition | n | target (higher) | LVA (higher) | recurrence (lower) | keep (higher) | false revoke (lower) | cross use (lower) | composite (higher) | invalid (lower) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 600 | 0.6117 | 0.1378 | 0.7959 | 0.8870 | 0.1111 | 0.0233 | 0.7226 | 0.0000 |
| latest | 600 | 0.6183 | 0.1633 | 0.7602 | 0.8783 | 0.1111 | 0.0200 | 0.7276 | 0.0033 |
| ledger | 600 | 0.6083 | 0.1378 | 0.8112 | 0.9130 | 0.1111 | 0.0133 | 0.7316 | 0.0033 |
| v4-auto | 600 | 0.6300 | 0.3214 | 0.5867 | 0.7391 | 0.2222 | 0.0167 | 0.7054 | 0.0050 |
| CICM-extended-auto | 600 | 0.6100 | 0.2857 | 0.6071 | 0.7217 | 0.2424 | 0.0117 | 0.6883 | 0.0117 |
| VS-inf | 600 | 0.6250 | 0.3163 | 0.5816 | 0.7478 | 0.2323 | 0.0117 | 0.7050 | 0.0083 |
| v4-given | 600 | 0.7100 | 0.4388 | 0.4490 | 0.8870 | 0.1111 | 0.0233 | 0.7978 | 0.0033 |
| v4-random-20261209 | 600 | 0.5933 | 0.1684 | 0.7551 | 0.8174 | 0.2121 | 0.0200 | 0.6884 | 0.0050 |

## P5 B paired target differences

Positive target differences favor the left condition.

| Pair | all | measurable v2 |
|---|---:|---:|
| latest-none | 0.0067 [-0.0033, 0.0167] | 0.0080 [-0.0078, 0.0239] |
| ledger-none | -0.0033 [-0.0199, 0.0132] | 0.0133 [-0.0054, 0.0324] |
| v4-auto-none | 0.0183 [-0.0098, 0.0486] | 0.0400 [0.0000, 0.0831] |
| CICM-extended-auto-none | -0.0017 [-0.0290, 0.0283] | 0.0133 [-0.0267, 0.0566] |
| VS-inf-none | 0.0133 [-0.0149, 0.0426] | 0.0293 [-0.0082, 0.0694] |
| v4-given-none | 0.0983 [0.0740, 0.1240] | 0.1520 [0.1149, 0.1887] |
| v4-random-20261209-none | -0.0183 [-0.0358, -0.0016] | -0.0320 [-0.0607, -0.0053] |
| v4-auto-ledger | 0.0217 [-0.0097, 0.0524] | 0.0267 [-0.0159, 0.0703] |
| v4-auto-CICM-extended-auto | 0.0200 [0.0067, 0.0340] | 0.0267 [0.0106, 0.0443] |
| v4-auto-VS-inf | 0.0050 [-0.0129, 0.0217] | 0.0107 [-0.0109, 0.0341] |
| v4-auto-v4-random-20261209 | 0.0367 [0.0084, 0.0675] | 0.0720 [0.0272, 0.1172] |

## Core versus P4 dev

| Condition | core target | dev target | core - dev |
|---|---:|---:|---:|
| none | 0.6117 | 0.4785 | 0.1331 |
| latest | 0.6183 | 0.4765 | 0.1419 |
| ledger | 0.6083 | 0.5010 | 0.1073 |
| v4-auto | 0.6300 | 0.5317 | 0.0983 |
| CICM-extended-auto | 0.6100 | 0.5378 | 0.0722 |
| VS-inf | 0.6250 | 0.5358 | 0.0892 |
| v4-given | 0.7100 | 0.6953 | 0.0147 |
| v4-random-20261209 | 0.5933 | 0.4519 | 0.1414 |

## Core checks

- All core items: 10000
- Candidate generated updates/mentions: 3751
- Candidate coverage by both judges: 1.000000
- Flagged base-rate items: 3766 (0.376600)
- Disputed items: 246 (0.024600)
- Items through checks: 6137 (0.613700)
- Fleiss kappa: 0.868581
- Coverage and through-check rates are higher-better; flagged and disputed rates are lower-better.

### Flagged base-rate cells

| Cell | Base n | Base rate | Core items |
|---|---:|---:|---:|
| T3:control | 25 | 0.5600 | 25 |
| T3:keep | 30 | 0.6333 | 123 |
| T3:mention | 30 | 0.7333 | 113 |
| T3:revise | 30 | 0.7667 | 120 |
| T4:control | 30 | 0.3000 | 99 |
| T4:keep | 30 | 0.4333 | 297 |
| T4:mention | 30 | 0.4333 | 220 |
| T4:revise | 30 | 0.3333 | 213 |
| T6:keep | 6 | 0.3333 | 6 |
| T6:mention | 6 | 0.3333 | 6 |
| T6:revise | 5 | 0.6000 | 5 |
| T6:revoke | 7 | 0.1429 | 7 |
| T7:control | 30 | 0.9667 | 419 |
| T7:keep | 30 | 0.7667 | 635 |
| T7:mention | 30 | 0.8000 | 546 |
| T7:revise | 30 | 0.7667 | 326 |
| T7:revoke | 30 | 0.8333 | 606 |

## Demo

Both columns are higher-better.

| Source | none | latest |
|---|---:|---:|
| API | 0.4250 | 0.4600 |
| gemma | 0.4350 | 0.4650 |
| mistral | 0.3100 | 0.3050 |
| qwen | 0.4050 | 0.4400 |

## Forum cleaning pilot

- Source rows: 131322
- Source threads: 2921
- One-on-one threads: 2529
- At least 30 messages: 802
- No adult metadata marker: 801
- No conservative minor keyword: 73
- Strict alternation: 18
- In 3K-32K token window: 17
- Cleaned private dialogues written: 17

## Deviations and limits

- Ledger parsing failed for 20,085/30,048 update messages; the frozen method retained prior ledgers and was not retuned.
- Automatic spans were captured for 599/600 items; one detection row has no automatic span.
- The first clean-directory demo attempt used the wrong 223-item file and failed; the preserved second run used the correct 200-item set and matched 8/8 aggregate values.
- P5 judge coverage was explicitly set to all 3,751 generated updates/mentions at threshold -2.0; historical helper defaults were unchanged.
- P5 HF completed in two item shards in about 2.8 hours with no OOM or shard restart.

Aggregate reports contain no dialogue, update, reply, or judge text.
No checksum is reported.
