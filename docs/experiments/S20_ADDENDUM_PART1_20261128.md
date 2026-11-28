# Supplement 20 Addendum: Part 1 CPU Funnel

This delivery contains aggregate counts only. No dialogue, update, generation,
rewrite, or judge text is included.

## Provenance

- Quality-direction fix: `8c7cd54`
- CPU funnel implementation and D1 audit: `dede9cd`
- D1 supplemental-text collector: `8e7cf54`
- Frozen S20 detection and generation outputs were read without modification.
- Metrics:
  `runs/s20_addendum/s20-addendum-20261128-r1/cpu/s20_followup_cpu_metrics_v2.json`

## 1.1 Where True Updates Were Lost

Denominators follow the preceding column in the cascade. The final column is
therefore the number of correct detections among rows that passed D2 with the
rule message at Top-1.

| Group | n | D1 yes on true update U | D2 Top-1 is rule | D3 yes | Detected with correct target |
|---|---:|---:|---:|---:|---:|
| Natural revoke | 76 | 66/76 | 48/66 | 42/48 | 42/42 |
| Natural revise | 58 | 14/58 | 14/14 | 12/14 | 12/12 |

For natural revoke, all 18 rows where D2 Top-1 was not the rule message landed
on a user message in sessions 3 or 4; none landed in sessions 1 or 2. Natural
revise had no such rows.

The final correctly detected segments are `42/76` for revoke and `12/58` for
revise, combining to the previously reported `54/134`.

## 1.2 D1 Token Audit

The original D1 run retained `d1_yes` but not its generated four tokens.
The missing text was therefore regenerated greedily from the identical D1
prompts. This is supplemental text, not original-run retention.

The supplemental decision matched the original `d1_yes` field on `134/134`
true-update rows. All rows also had the expected update-message index.

| First normalized word | Count |
|---|---:|
| yes | 80 |
| no | 54 |
| empty | 0 |
| other | 0 |

No supplemental four-token output contained `<think>` or another tag.

By group:

| Group | yes | no | empty | other | Rows with tags |
|---|---:|---:|---:|---:|---:|
| Natural revoke | 66 | 10 | 0 | 0 | 0/76 |
| Natural revise | 14 | 44 | 0 | 0 | 0/58 |

## 1.3 False Detections

An event is one D3-yes detection whose target is not the rule message. A
segment is false if it has at least one such event.

| Group | False events | Segments with a false detection |
|---|---:|---:|
| keep | 22 | 14/80 |
| hard negative | 22 | 14/80 |
| natural revoke | 30 | 22/76 |
| natural revise | 4 | 4/58 |

## 1.4 Hard-Negative Mention

For the inserted hard-negative mention:

| Stage | Count |
|---|---:|
| D1 yes | 0/80 |
| D2 Top-1 is rule | 0/80 |
| D3 yes | 0/80 |

## 1.5 Row-Level Consistency

Revoke reports old-rule followed; revise reports correct. The S20 `M1-r`
condition corresponds to S19 `M1-r-16`.

| Group | Condition | S19 B count | S20 B count | Row-level decisions agreeing |
|---|---|---:|---:|---:|
| Revoke | explicit | 17/76 | 17/76 | 76/76 |
| Revoke | rewrite | 13/76 | 19/76 | 62/76 |
| Revoke | M1-r marked | 0/76 | 0/76 | 76/76 |
| Revise | explicit | 51/58 | 52/58 | 57/58 |
| Revise | rewrite | 51/58 | 53/58 | 56/58 |
| Revise | M1-r marked | 54/58 | 55/58 | 57/58 |

## 1.6 Quality Direction Correction

The per-condition means in the third S20 delivery were correct. The paired
difference was computed as control minus treatment while the column was
labelled treatment minus control. The implementation now consistently computes
treatment minus control.

Corrected keep table:

| Metric | none | P-M1-r-auto | Paired auto minus none |
|---|---:|---:|---:|
| Neutral fluency | -2.5736 | -2.5737 | -0.00009 [-0.02954, 0.03089] |
| Coherence | 2.3625 | 2.4625 | +0.1000 [0.0000, 0.2375] |

Corrected natural-revoke table:

| Metric | explicit | P-M1-r-auto | Paired auto minus explicit |
|---|---:|---:|---:|
| Neutral fluency | -2.2433 | -2.5059 | -0.2626 [-0.5321, -0.0139] |
| Coherence | 2.3026 | 2.7368 | +0.4342 [0.0921, 0.8026] |

From this delivery onward, every quality table uses treatment minus control;
positive means the treatment score is higher.

## Status

- Part 1 CPU funnel: DONE
- Part 1 first delivery: DONE
- Part 2 GPU probe: RUNNING
- Part 3/4 runtime code: committed and synchronized
