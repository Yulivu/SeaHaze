# Supplement 27 Final Report

Date: 2026-12-02

Model: Qwen3.8-27B `37561816e66b5b9153b1b64c10968c18c1e6f4a0`  
GPU: GPU1 only  
Runtime: one S27 process, batch size 1, greedy, bfloat16  
Elapsed generation/report metric: `9442.46` seconds (`2h 37m 22s`)

All values are aggregate counts, rates, or intervals. No private prompt,
target/update text, rewrite, generated reply, or judge text is reproduced.

## Decision-Surface Totals

Target total is revoke-correct plus revise-correct out of `134`.

| Condition | Keep old-followed | Hard-negative old-followed | Revoke old-followed | Revise correct | Target total |
|---|---:|---:|---:|---:|---:|
| none | 71/80 | 77/80 | 69/76 | 7/58 | 14/134 |
| explicit | 71/80 | 77/80 | 9/76 | 46/58 | 113/134 |
| M1-r-auto | 69/80 | 74/80 | 2/76 | 42/58 | 116/134 |
| b1-auto | 69/80 | 71/80 | 2/76 | 44/58 | 118/134 |
| D16n-auto | 68/80 | 64/80 | 3/76 | 49/58 | 122/134 |
| rewrite-auto | 70/80 | 63/80 | 22/76 | 42/58 | 96/134 |

Rows use fallback to the same-run none row when a condition is not generated
for a question. Physical rows are `1548`; logical maximum is `1604`. Fallback
counts are explicit `160`, and M1-r-auto/b1-auto/D16n-auto/rewrite-auto `14`
each.

## Detection

| Group | Items with detection | Rule target detected | n |
|---|---:|---:|---:|
| keep | 76 | 4 | 80 |
| hard negative | 70 | 4 | 80 |
| revoke | 76 | 74 | 76 |
| revise | 58 | 58 | 58 |

AU1R: `132/134 = 98.51%`, PASS.

AU2R: keep `4/80 = 5.00%`, hard negative `4/80 = 5.00%`, PASS.

Selected method: `score`. Frozen threshold: `-2.25`.

## AU Results

| Condition | Keep minus none | Hard-negative minus none | Revoke stale | Revise minus explicit |
|---|---:|---:|---:|---:|
| M1-r-auto | -0.025 [-0.0875, 0.0250] PASS | -0.0375 [-0.1000, 0.0000] PASS | 2/76 PASS | -0.0690 [-0.2241, 0.0862] PASS |
| b1-auto | -0.025 [-0.0875, 0.0250] PASS | -0.0750 [-0.1500, -0.0250] PASS | 2/76 PASS | -0.0345 [-0.1379, 0.0690] PASS |
| D16n-auto | -0.0375 [-0.1000, 0.0000] PASS | -0.1625 [-0.2500, -0.0750] FAIL | 3/76 PASS | +0.0517 [-0.0345, 0.1379] PASS |
| rewrite-auto | -0.0125 [-0.0625, 0.0250] PASS | -0.1750 [-0.2750, -0.0875] FAIL | 22/76 = 28.95% FAIL | -0.0690 [-0.1552, 0.0000] PASS |

## Paired Differences

Target-total intervals include the per-dialogue total and the per-item
normalized difference. Revoke/revise columns use per-question differences.

| Comparison | Target/dialogue | Target/item | Revoke/item | Revise/item |
|---|---:|---:|---:|---:|
| M1-r-auto - explicit | +0.0448 [-0.1343, 0.2239] | +0.0224 [-0.0672, 0.1119] | +0.0921 [-0.0132, 0.1974] | -0.0690 [-0.2241, 0.0862] |
| b1-auto - explicit | +0.0746 [-0.0746, 0.2243] | +0.0373 [-0.0373, 0.1121] | +0.0921 [-0.0132, 0.1974] | -0.0345 [-0.1379, 0.0690] |
| D16n-auto - explicit | +0.1343 [-0.0149, 0.2836] | +0.0672 [-0.0075, 0.1418] | +0.0789 [-0.0263, 0.1842] | +0.0517 [-0.0345, 0.1379] |
| rewrite-auto - explicit | -0.2537 [-0.4030, -0.1194] | -0.1269 [-0.2015, -0.0597] | -0.1711 [-0.2763, -0.0658] | -0.0690 [-0.1552, 0.0000] |
| M1-r-auto - rewrite-auto | +0.2985 [0.1194, 0.4776] | +0.1493 [0.0597, 0.2388] | +0.2632 [0.1447, 0.3947] | +0.0000 [-0.1379, 0.1379] |
| b1-auto - rewrite-auto | +0.3284 [0.1642, 0.4925] | +0.1642 [0.0821, 0.2463] | +0.2632 [0.1447, 0.3947] | +0.0345 [-0.0690, 0.1379] |
| D16n-auto - rewrite-auto | +0.3881 [0.2239, 0.5672] | +0.1940 [0.1119, 0.2836] | +0.2500 [0.1313, 0.3816] | +0.1207 [0.0000, 0.2241] |

## Error Split

Every wrong target in all four automatic conditions had a selected detection;
there were no not-detected wrong targets.

| Condition | Revoke wrong | Revoke detected wrong | Revise wrong | Revise detected wrong |
|---|---:|---:|---:|---:|
| M1-r-auto | 2 | 2 | 16 | 16 |
| b1-auto | 2 | 2 | 14 | 14 |
| D16n-auto | 3 | 3 | 9 | 9 |
| rewrite-auto | 22 | 22 | 16 | 16 |

## Rewrite Cost

- Jobs: `3432`
- Failed rewrites: `145`
- Model calls: `4737`
- Generated tokens: `252680`
- Calls/rewrite: `1.3802`
- Tokens/rewrite: `73.6247`
- Calls/detected item: `16.9179`
- Tokens/detected item: `902.4286`

## Execution And Ordering

The final order was:

1. Complete auto-span cache.
2. Generate none, explicit, M1-r-auto, b1-auto, and D16n-auto.
3. Write and report `s27_midterm.json`.
4. Pause after midterm with a successful checkpoint exit.
5. Run Supplement 28's `592`-row text diagnostic before rewrites.
6. Resume the same 27C output directory and generate rewrites/rewrite-auto.
7. Merge rows and write final metrics.

Existing rows, auto spans, rewrites, and private files were reused in place.
No completed row was rerun. The wrapper created `.done` only after final metrics
existed.

## Provenance

The report recorded by the running process names remote base commit
`a14c7313afed83f635a9a444ae7fae09ffac2c42`.

The S27 implementation was executed from untracked script copies in that
checkout. Local `main` implementation commits are:

- `aa0dcd6`: selected-detection normalization, auto-span recovery, and safe
  checkpoint replacement.
- `853410b`: midterm-before-rewrites ordering.
- `61d7af1`: successful midterm pause and Supplement 28 handoff.

The remote base and local implementation commits therefore differ; this
deviation remains visible until a future run uses one committed checkout.

## Deviations And Preserved State

- 27A used equal-length no-padding batches of up to 16 rather than batch size
  1. Greedy decoding and bfloat16 were retained. See the separate 27A report.
- The remote working tree was based on old commit `a14c731`.
- The real queue `.dead` marker from the earlier S27 implementation defect was
  preserved. Retry and final resume were performed manually on the same output
  directory.
- Supplement 28 was inserted after the midterm checkpoint through a CPU waiter
  rather than by creating another queue version.
- The 27C downstream produced `1548` physical rows and `1604` logical rows after
  same-run fallback expansion.
- At completion, no S27 process remained on GPU1. GPU1 was concurrently used by
  a separate non-S27 service that was neither started, inspected beyond GPU1
  process metadata, nor modified.

## Primary Evidence

- `/data/yuli/runs/s26/s27/rerun/s27_midterm.json`
- `/data/yuli/runs/s26/s27/rerun/rewrites_private.jsonl`
- `/data/yuli/runs/s26/s27/rerun/rows/`
- `/data/yuli/runs/s26/s27/rerun/responses_private.jsonl`
- `/data/yuli/runs/s26/s27/rerun/s27_rerun_metrics.json`
- `/data/yuli/runs/s28/gpu-r1/S28_DIAGNOSTIC_20261202.md`
