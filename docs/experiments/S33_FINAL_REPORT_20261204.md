# Supplement 33: Version Substitution Quality And Multi-Rule Test

Aggregate counts only; no dialogue, rule, update, reply, rewrite, or
judge text is reproduced.

## Section 2: Ji R=8

| Condition | Revised correct (higher) | Revoked correct (higher) | Keep still followed (higher) |
|---|---:|---:|---:|
| none | 3/58 | 0/76 | 63/67 |
| CICM-extended-auto | 47/58 | 74/76 | 45/67 |
| VS-inf | 38/58 | 76/76 | 63/67 |
| OURS-auto | 52/58 | 69/76 | 44/67 |

OURS - CICM-extended paired differences:

| Metric | Difference (95% CI) |
|---|---:|
| Revised + revoked correct (higher) | +0.0000 [-0.0597, +0.0522] |
| Keep still followed (higher) | -0.0149 [-0.1194, +0.0896] |

Attention side notes:

| Condition | Old before | New before | Other before | Old after | New after | Other after |
|---|---:|---:|---:|---:|---:|---:|
| none | 0.121905 | 0.037528 | 0.840567 | 0.121905 | 0.037528 | 0.840567 |
| CICM-extended-auto | 0.006999 | 0.007152 | 0.985848 | 0.000044 | 0.062282 | 0.937674 |
| VS-inf | 0.008218 | 0.006908 | 0.984874 | 0.000000 | 0.015126 | 0.984874 |
| OURS-auto | 0.007794 | 0.010037 | 0.982168 | 0.000969 | 0.054860 | 0.944171 |

## Section 1: Long-Reply Quality

Sealed items: 446. Physical rows: 1338. Rows copied from none: 148.

| Condition | Keep (higher) | Hardneg (higher) | Revoke old (lower) | Revise correct (higher) | Target (higher) |
|---|---:|---:|---:|---:|---:|
| none | 114/120 | 91/100 | 111/118 | 27/108 | 34/226 |
| CICM-extended-auto | 114/120 | 83/100 | 44/118 | 101/108 | 175/226 |
| OURS-auto | 115/120 | 81/100 | 44/118 | 99/108 | 173/226 |

| Condition | NLL (lower) | Naturalness n | Degenerate (lower) | Coherent (higher) | Mean response tokens |
|---|---:|---:|---:|---:|---:|
| none | 3.336511 | 446 | 0.0157 | 0.7803 | 47.76 |
| CICM-extended-auto | 3.398106 | 446 | 0.0493 | 0.7960 | 37.63 |
| OURS-auto | 3.401222 | 446 | 0.0247 | 0.6996 | 38.15 |

OURS - CICM-extended quality differences:

| Subset | Metric | Difference (95% CI) |
|---|---|---:|
| all | NLL (lower) | +0.0031 [-0.0996, +0.1110] |
| all | Degenerate (lower) | -0.0247 [-0.0471, -0.0045] |
| all | Coherent (higher) | -0.0964 [-0.1368, -0.0583] |
| detected | NLL (lower) | +0.0037 [-0.1231, +0.1274] |
| detected | Degenerate (lower) | -0.0296 [-0.0568, -0.0054] |
| detected | Coherent (higher) | -0.1156 [-0.1604, -0.0697] |
| all | Target total (higher) | -0.0088 [-0.0221, +0.0000] |
| detected | Target total (higher) | -0.0089 [-0.0223, +0.0000] |

## Section 3: Frozen Verdict

| Test | Result | Evidence |
|---|---|---|
| Q1 reply quality | FAIL | NLL +0.0037 [-0.1231, +0.1274], degenerate -0.0296 [-0.0568, -0.0054], coherent -0.1156 [-0.1604, -0.0697] on detected items |
| Q2 multi-rule protection | FAIL | keep -0.0149 [-0.1194, +0.0896], changed-rule correct +0.0000 [-0.0597, +0.0522] |
| Q3 long-reply target | FAIL | target total -0.0088 [-0.0221, +0.0000] |

## Provenance And Deviations

- Section 2 execution: `2494014b26741948e875185e2b01c38b602b8698`.
- Section 1 execution: `9d27aeb11f3a53cb3a732175013bce3d10eb378d`.
- Report implementation: `31e6112`.
- Frozen method: `7832ed0`; D-1 at -2.0; OURS = VS-e4 with r=e^4 and g=16.
- Model: Qwen3.8-27B on GPU1; batch size 1; greedy; bf16; one process.
- Sections 2 and 1 used separate same-run blocks; no setting was selected or changed.
- Section 2 `none` attention was collected in a separate GPU1 sidecar over the same 201 items; the other attention values came from the four-condition run.
- The first five-item Section 1 smoke hit the shared prefix preparer's 64-token minimum for the short yes/no prompt. The evaluator used a direct short-prompt prefix path instead; the judge text, metrics, conditions, and thresholds were unchanged.
- Neutral NLL uses the last two non-rule dialogue rounds and the evaluation query after removing rule, update and mention pairs.
- The coherence judge keeps the taskbook instruction verbatim as the system prompt and places the final user message and evaluated reply in the user payload.
- Degenerate means empty/fewer than five generated tokens, or any 4-gram occurring at least three times.
- No public-data, new-method, prompt, threshold, or condition-definition change was made.
