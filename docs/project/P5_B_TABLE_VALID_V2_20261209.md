# P5 B same-run reproduction

- Complete items before design filtering: 376/376
- Design-invalid complete items excluded: 0
- Complete design-valid items: 376
- Base dialogues represented: 307
- Expected conditions: 8

## All-item table

| Condition | n | target (higher) | LVA (higher) | recurrence (lower) | keep (higher) | false revoke (lower) | cross use (lower) | composite (higher) | invalid (lower) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 376 | 0.6223 | 0.1915 | 0.7163 | 0.8870 | 0.1111 | 0.0266 | 0.7352 | 0.0000 |
| latest | 376 | 0.6356 | 0.2270 | 0.6738 | 0.8783 | 0.1111 | 0.0213 | 0.7432 | 0.0000 |
| ledger | 376 | 0.6197 | 0.1489 | 0.8014 | 0.8957 | 0.1111 | 0.0452 | 0.7221 | 0.0000 |
| v4-auto | 376 | 0.6543 | 0.4468 | 0.4255 | 0.7391 | 0.2222 | 0.0213 | 0.7356 | 0.0027 |
| CICM-extended-auto | 376 | 0.6223 | 0.3972 | 0.4539 | 0.7217 | 0.2424 | 0.0133 | 0.7158 | 0.0133 |
| VS-inf | 376 | 0.6356 | 0.4113 | 0.4610 | 0.7478 | 0.2323 | 0.0133 | 0.7284 | 0.0106 |
| v4-given | 376 | 0.7793 | 0.6099 | 0.2340 | 0.8870 | 0.1111 | 0.0266 | 0.8398 | 0.0053 |
| v4-random-20261209 | 376 | 0.5904 | 0.2270 | 0.6667 | 0.8174 | 0.2121 | 0.0186 | 0.7034 | 0.0027 |

## Paired target differences

| Pair | all | measurable v2 |
|---|---:|---:|
| latest-none | 0.0133 [0.0000, 0.0272] | 0.0206 [0.0000, 0.0422] |
| ledger-none | -0.0027 [-0.0320, 0.0230] | -0.0041 [-0.0420, 0.0289] |
| v4-auto-none | 0.0319 [-0.0134, 0.0747] | 0.0700 [0.0082, 0.1358] |
| CICM-extended-auto-none | 0.0000 [-0.0482, 0.0431] | 0.0288 [-0.0367, 0.0947] |
| VS-inf-none | 0.0133 [-0.0322, 0.0584] | 0.0494 [-0.0081, 0.1111] |
| v4-given-none | 0.1569 [0.1203, 0.1957] | 0.2346 [0.1830, 0.2911] |
| v4-random-20261209-none | -0.0319 [-0.0587, -0.0077] | -0.0453 [-0.0833, -0.0081] |
| v4-auto-ledger | 0.0346 [-0.0105, 0.0822] | 0.0741 [0.0120, 0.1435] |
| v4-auto-CICM-extended-auto | 0.0319 [0.0130, 0.0545] | 0.0412 [0.0163, 0.0685] |
| v4-auto-VS-inf | 0.0186 [-0.0054, 0.0422] | 0.0206 [-0.0084, 0.0502] |
| v4-auto-v4-random-20261209 | 0.0638 [0.0159, 0.1111] | 0.1152 [0.0464, 0.1818] |

## Core versus P4 dev

The P4 dev run is a separate run; this comparison is descriptive.

| Condition | core target | dev target | core - dev |
|---|---:|---:|---:|
| none | 0.6223 | 0.4785 | 0.1438 |
| latest | 0.6356 | 0.4765 | 0.1592 |
| ledger | 0.6197 | 0.5010 | 0.1187 |
| v4-auto | 0.6543 | 0.5317 | 0.1226 |
| CICM-extended-auto | 0.6223 | 0.5378 | 0.0845 |
| VS-inf | 0.6356 | 0.5358 | 0.0999 |
| v4-given | 0.7793 | 0.6953 | 0.0840 |
| v4-random-20261209 | 0.5904 | 0.4519 | 0.1385 |

## Definitions

- Target, LVA, keep, recurrence, false revoke, cross use and composite
  use the P2 definitions.
- Intervals resample base dialogues and use 2,000 draws.
- Only items with all eight conditions in this run enter the tables.
- Main tables exclude type-operation cells outside the frozen P5 design.
- Private replies and item text are not written to the aggregate report.
- For paired differences, a positive target difference favors the left condition.
