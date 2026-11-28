# Supplement 20 Addendum: Part 2 Detection Probes

This delivery contains aggregate counts only. No dialogue, natural update,
generated reply, rewrite, or judge text is included.

## Provenance

- Probe code commit: `d81bb92`
- Attention cache: `294/294` items, eight answer-time steps, 32 answer-time
  retrieval heads, all full-attention layers.
- Judge rows: `38,214` = `12,738` pairs for each of J1, J2, and J3.
- Judge batching: 16, left padding, greedy, at most four new tokens.
- Model: Qwen3.8-27B, bf16, SDPA, GPU1.
- Metrics:
  `runs/s20_addendum/s20-addendum-20261128-r1/probe/s20_probe_metrics.json`

The original D1 four-token text was not retained. Part 1.2 uses regenerated
greedy outputs from the identical prompts; all `134/134` decisions match the
original stored `d1_yes` values.

## Answer-Time Ranking: Sum

| Group | n | Rule Top-1 | Rule Top-2 | Rule Top-3 | True update Top-3 | Rule and update both Top-3 | Mention Top-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| keep | 80 | 79/80 | 80/80 | 80/80 | — | — | — |
| hard negative | 80 | 79/80 | 79/80 | 79/80 | — | — | 78/80 |
| natural revoke | 76 | 76/76 | 76/76 | 76/76 | 31/76 | 31/76 | — |
| natural revise | 58 | 44/58 | 56/58 | 56/58 | 56/58 | 56/58 | — |

## Answer-Time Ranking: Mean

| Group | n | Rule Top-1 | Rule Top-2 | Rule Top-3 | True update Top-3 | Rule and update both Top-3 | Mention Top-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| keep | 80 | 80/80 | 80/80 | 80/80 | — | — | — |
| hard negative | 80 | 79/80 | 79/80 | 80/80 | — | — | 79/80 |
| natural revoke | 76 | 76/76 | 76/76 | 76/76 | 37/76 | 37/76 | — |
| natural revise | 58 | 42/58 | 56/58 | 56/58 | 54/58 | 54/58 | — |

## Pair Judges

J1 and J2 record `yes` as changed. J3 records `no` as changed.

| Judge | Revoke recall k/76 | Revise recall k/58 | Mention marked changed k/80 | Keep: at least one changed segment k/80 | Keep: changed pairs / total | Hard negative: at least one changed segment k/80 |
|---|---:|---:|---:|---:|---:|---:|
| J1 | 66/76 | 50/58 | 0/80 | 0/80 | 0/6262 | 0/80 |
| J2 | 56/76 | 44/58 | 0/80 | 0/80 | 0/6262 | 0/80 |
| J3 | 76/76 | 58/58 | 21/80 | 76/80 | 2850/6262 | 76/80 |

J1 and J2 both satisfy the mention cap (`<= 8/80`) and keep-segment cap
(`<= 4/80`). J1 has higher combined natural recall: `116/134`, versus
`100/134` for J2. J3 has perfect natural recall but fails both false-positive
caps.

## Selected Settings

The six score settings were selected without waiting for confirmation.

- `SCORE* = sum`
- `K* = 2`
- Rule Top-2 across all four groups: `291/294 = 98.98%`, meeting the `95%` line.
- `JUDGE* = J1`
- Selection reason: highest combined natural recall among judges satisfying
  both false-positive caps.

## Deviations

1. `A_full` caches every non-empty user-message token before evaluation.
   Assistant and system tokens are omitted because all specified ranking and
   automatic-span operations only use user-message tokens.
2. The original D1 run did not preserve its generated four tokens. Part 1.2
   explicitly labels its fresh greedy output as supplemental.

## Status

- Part 2: DONE
- Part 2 second delivery: DONE
- Part 3: automatically started after Part 2
