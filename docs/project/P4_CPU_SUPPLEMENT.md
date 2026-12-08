# P4 CPU supplement: B3 and Q8

Date: 2026-12-08

## B3

Exact / update-only recall by ambiguity:

| Detector | L0 | L1 | L2 | L3 | L0 twins |
|---|---:|---:|---:|---:|---:|
| Pair detector | .180 / .222 | .034 / .041 | .064 / .083 | .000 / .000 | .196 / .256 |
| D-1 K=2 | .144 / .384 | .075 / .299 | .091 / .356 | .028 / .127 | .131 / .363 |
| D-1 K=4 | .155 / .324 | .131 / .332 | .167 / .413 | .042 / .127 | .125 / .292 |
| D-1 K=8 | .236 / .356 | .179 / .381 | .231 / .443 | .042 / .099 | .196 / .310 |

True update stage-A rank: 242/887 in top 8, 726/887 in top 16,
863/887 in top 24; median rank `12`, p90 `18`.

Within-setting score rank:

| Detector | Known pairs | Top 1 | Top 4 | Top 8 | Not in candidate set |
|---|---:|---:|---:|---:|---:|
| Pair detector | 447/490 unique history pairs | 66 | 112 | 179 | 43 |
| D-1 K=2 | 280/887  item pairs | 96 | 130 | 159 | 607 |
| D-1 K=4 | 278/887 | 133 | 176 | 196 | 609 |
| D-1 K=8 | 428/887 | 191 | 263 | 294 | 459 |

Score quantiles, true vs false:

| Detector | Class | n | Mean | Median | p10 | p90 |
|---|---|---:|---:|---:|---:|---:|
| Pair | true | 447 | -5.049 | -5.875 | -8.813 | +1.750 |
| Pair | false | 52,584 | -5.086 | -4.875 | -8.375 | -2.250 |
| D-1 K=2 | true | 280 | -3.706 | -4.625 | -8.750 | +2.750 |
| D-1 K=2 | false | 24,562 | -5.330 | -5.250 | -8.500 | -2.250 |
| D-1 K=4 | true | 278 | -2.629 | -2.563 | -8.500 | +2.125 |
| D-1 K=4 | false | 29,648 | -5.008 | -4.875 | -8.438 | -2.000 |
| D-1 K=8 | true | 428 | -2.957 | -3.625 | -8.500 | +2.125 |
| D-1 K=8 | false | 57,072 | -4.725 | -4.500 | -8.313 | -1.875 |

## Q8

The first-token ratio includes message rendering/preparation, prefix-cache
read, prefill, any attention intervention, and choosing the first token. It
does not include model loading or offline detection/ledger construction.

`25,883` is correct but is not a copy of Q2's setting-index call count. It is
the sum of D-1's two user-message scan sets (`15,771 + 10,112`). D-1's
`50,299` J1 scores are `30,642 + 19,657`.

All D-1 scans and J1 scores can run when each user message arrives and be
cached. They are not answer-time work. Ledger construction is likewise
offline/cacheable; its observed total was 25,883 calls, 4,369,609 input tokens
and 1,833,949 output tokens.

| Condition | Extra answer-time forwards | Extra answer-time prefill tokens | Offline calls |
|---|---:|---:|---:|
| none | 0 | 0 | 0 |
| v4-auto | 0 | 0 | 0 per answer after cached detection |
| ledger | 0 | median +68, mean +71.85 | one per user message |
| ledger+v4-auto | 0 | median +68, mean +71.85 | one per user message |

The measured answer-path first-token ratios remain v4-auto
`1.0608` and ledger `1.0186` versus none.

