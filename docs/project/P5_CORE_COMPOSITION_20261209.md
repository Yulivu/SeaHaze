# P5 F2 core composition

- Items: 10000
- Base dialogues: 1015
- History units: 1706
- Non-empty composition cells: 502

Full CSV: `core_composition_cells.csv`

| Type | Items |
|---|---:|
| T1 | 471 |
| T2 | 300 |
| T3 | 491 |
| T4 | 1063 |
| T5 | 300 |
| T6 | 24 |
| T7 | 2532 |
| T8 | 4819 |

| Operation | Items |
|---|---:|
| control | 4682 |
| keep | 1567 |
| mention | 1302 |
| revise | 955 |
| revoke | 1494 |

| Ambiguity | Items |
|---|---:|
| L0 | 6251 |
| L1 | 1823 |
| L2 | 1716 |
| L3 | 210 |

| R | Items |
|---|---:|
| 1 | 4117 |
| 4 | 3262 |
| 8 | 2621 |

| History | Items |
|---|---:|
| 16K | 1152 |
| 32K | 246 |
| 8K | 8602 |

## T2/T5 operation composition

- T2: {'control': 189, 'keep': 26, 'mention': 34, 'revise': 26, 'revoke': 25}
- T5: {'control': 8, 'keep': 89, 'mention': 68, 'revise': 65, 'revoke': 70}

## Checks

- Base-rate screen: not run for the F2 core.
- Judge consistency check: not run for the F2 core; no judge labels are present.
