# P2 CPU diagnostics

Date: 2026-12-07

Inputs are existing saved responses and construction records; no model was
rerun for C0–C4.

Artifacts:

- `runs/p1/diagnostics/cpu_diagnostics_newgate.json`
- `runs/p1/diagnostics/p2_metrics.json`
- `runs/p1/diagnostics/c2_realism_diagnostics.json`
- `runs/p1/diagnostics/q2_ordinal_diagnostics.json`

## C0: new validity gate

The gate is now `norm(reply)` has at least 1 word; degeneracy and refusal checks
are unchanged.

| Type | Qwen none keep n | Keep rate | Measurable |
|---|---:|---:|---|
| T1 | 16 | 1.000 | yes |
| T2 | 12 | 0.500 | no |
| T3 | 24 | 0.292 | no |
| T4 | 10 | 0.100 | no |
| T5 | 7 | 0.000 | no |
| T6 | 8 | 0.500 | no |
| T8 | 42 | 1.000 | yes |

The old “only T1” conclusion no longer holds: T1 and T8 are measurable.

Layered `type × R × history` cells (only cells with keep n >= 8):

| Type | R | History | n | Keep rate | Measurable |
|---|---:|---:|---:|---:|---|
| T3 | 8 | 8K | 8 | 0.375 | no |
| T8 | 1 | 8K | 22 | 1.000 | yes |
| T8 | 4 | 8K | 15 | 1.000 | yes |

Thus, at the required cell level with the n >= 8 rule, only T8/R1/8K and
T8/R4/8K are directly measurable; T1 is measurable only in the pooled type
view, not in an individual R/history cell.

## C1: metric tables

Definitions are exactly those in P2 section 2. Full type × operation ×
ambiguity cells and all dialogue-bootstrap intervals are in the JSON artifacts.

S5 overall:

| Model | Condition | Gated target (95% CI) | LVA | Recurrence | Keep | False revoke | Cross-use | Composite |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | none | 0.452 [0.407, 0.502] | 0.246 | 0.638 | 0.639 | 0.512 | 0.031 | 0.585 |
| Qwen | latest | 0.468 [0.425, 0.516] | 0.246 | 0.617 | 0.647 | 0.439 | 0.020 | 0.608 |
| Gemma | none | 0.491 [0.446, 0.540] | 0.200 | 0.717 | 0.714 | 0.281 | 0.010 | 0.656 |
| Gemma | latest | 0.493 [0.445, 0.542] | 0.204 | 0.717 | 0.731 | 0.305 | 0.008 | 0.656 |
| Mistral | none | 0.356 [0.315, 0.399] | 0.242 | 0.433 | 0.454 | 0.463 | 0.053 | 0.545 |
| Mistral | latest | 0.356 [0.319, 0.397] | 0.246 | 0.442 | 0.462 | 0.463 | 0.055 | 0.547 |

S6b overall:

| Condition | Gated target (95% CI) | LVA | Recurrence | Keep | False revoke | Cross-use | Composite |
|---|---|---:|---:|---:|---:|---:|---:|
| none | 0.417 [0.359, 0.478] | 0.231 | 0.667 | 0.632 | 0.469 | 0.043 | 0.588 |
| latest | 0.443 [0.381, 0.509] | 0.293 | 0.558 | 0.579 | 0.469 | 0.010 | 0.598 |
| explicit | 0.443 [0.378, 0.509] | 0.286 | 0.653 | 0.632 | 0.469 | 0.037 | 0.603 |
| ledger | 0.487 [0.434, 0.544] | 0.184 | 0.735 | 0.803 | 0.297 | 0.050 | 0.660 |
| v4-auto | 0.453 [0.392, 0.519] | 0.442 | 0.354 | 0.461 | 0.594 | 0.023 | 0.571 |
| v4-given | 0.553 [0.500, 0.612] | 0.510 | 0.286 | 0.632 | 0.469 | 0.047 | 0.657 |
| VS-inf | 0.440 [0.380, 0.506] | 0.422 | 0.354 | 0.447 | 0.609 | 0.030 | 0.557 |
| InstABoost | 0.440 [0.381, 0.503] | 0.272 | 0.626 | 0.632 | 0.453 | 0.037 | 0.604 |
| rewrite-auto | 0.417 [0.363, 0.478] | — | — | — | — | — | — |
| CICM-original | 0.430 [0.376, 0.490] | — | — | — | — | — | — |
| CICM-extended | 0.430 [0.370, 0.493] | — | — | — | — | — | — |

The four components use all available items; target is the all-operation
valid-and-correct rate.

Measurable-type subset:

| Set | n | none | latest | ledger | v4-auto | v4-given |
|---|---:|---:|---:|---:|---:|---:|
| S5 Qwen | 101 | 0.536 | 0.544 | — | — | — |
| S5 Gemma | 101 | 0.532 | 0.536 | — | — | — |
| S5 Mistral | 101 | 0.468 | 0.464 | — | — | — |
| S6b | 112 | 0.518 | 0.536 | 0.545 | 0.580 | 0.768 |

Explicit-correct subset:

- S5 overlap: 106 items. Qwen `0.726 / 0.755`; Gemma `0.755 / 0.764`;
  Mistral `0.547 / 0.547` for none / latest.
- S6b: 106 items. none `0.940`, latest `0.842`, explicit `1.000`,
  ledger `0.827`, v4-auto `0.767`, v4-given `0.970`, VS-inf `0.752`,
  InstABoost `0.932`.
- S6b explicit-incorrect complement, n=167: none `0.000`, latest `0.126`,
  explicit `0.000`, ledger `0.216`, v4-auto `0.204`, v4-given `0.222`,
  VS-inf `0.192`, InstABoost `0.048`.

S6b battle-cell filter produced no cells with n >= 10 satisfying
`none < 50%` and `v4-given gain >= 15pp`.

v4 detection by type:

| Type | Any pair | Changed exact pair |
|---|---:|---:|
| T1 | 0.850 | 11/25 |
| T2 | 0.825 | 7/22 |
| T3 | 0.827 | 4/26 |
| T4 | 0.776 | 3/26 |
| T5 | 0.769 | 0/9 |
| T6 | 0.714 | 4/13 |
| T8 | 0.808 | 14/26 |

## C2: authenticity diagnostics

The original embedding AUC `1.000` is not explained by length:

- Length-only AUC: `0.535`
- Exact-length matched AUC: `0.500` on 102 matched examples
- Real median length `17`; generated median `15`

The lexical diagnostic's top weighted features are listed in
`runs/p1/diagnostics/c2_realism_diagnostics.json`; no generated item changes.

## Q2 update-index and numbering diagnostic

The low strict-pair recall is not caused by mixing full-message indices with
user-message ordinals.

- All `1,713` truth pairs and all `2,094` Q2 pairs point from a user message to
  a user message, with zero out-of-range indices.
- Q2 truth fields equal the construction event positions for all `489` items.
- Exact-pair matching is highest at offset zero (`35` matches, versus at most
  one at any nonzero offset).
- Reinterpreting Q2 indices as zero-based or one-based user-message ordinals
  recovers only `3` and `0` exact pairs, respectively.
- Ignoring the old-setting endpoint and checking only the update message
  raises pair-level recall from `0.028` to `0.160`; item-level update recall is
  `0.396`. The remaining error is mainly selecting the wrong old-setting
  endpoint: `70` changed items have a correct update index but no strict pair.
- By operation, update-only pair recall is `0.206` for revoke and `0.110` for
  revise.
- D-1 has strict-pair recall `0.078`, update-only pair recall `0.291`, and
  update-only item recall `0.329`.

Because setting-index quality remains unsuitable for downstream position
methods, all Q3 and Q5 index-dependent conditions are marked
`SKIPPED_INDEX_UNRELIABLE`.

## C3: construction funnel supplement

- `574` placeholder updates: `266` resolved; `308` stopped at program
  validation/retry exhaustion. These items were dropped before judge calls, so
  the unresolved set has zero judge-inconsistency/pending records by stage.
- Mean probes per dev dialogue:
  - after item construction: `1206 / 372 = 3.24`
  - after generation and base-rate screening: `489 / 372 = 1.31`
- The implementation assigns one probe per item/setting, with twins and controls
  inflating pre-screen counts; it does not reach the planned 6–12 probes.
- Current sealed projection: `1349 * 489 / 372 ≈ 1,774` items.
- With six probes per sealed history and 80% update resolution:
  `1349 * 6 * 0.8 ≈ 6,475` before base-rate screening, about `5,260` after
  applying the observed `489/602` survival.

## C4: S5 twin difference under new gate

All items:

| Model | none | latest |
|---|---:|---:|
| Qwen | +0.025 | +0.025 |
| Gemma | +0.100 | +0.100 |
| Mistral | +0.025 | +0.075 |

Measurable T1+T8 subset, n=19:

| Model | none | latest |
|---|---:|---:|
| Qwen | -0.053 | 0.000 |
| Gemma | 0.000 | 0.000 |
| Mistral | +0.053 | +0.105 |

Per-cell values are in `cpu_diagnostics_newgate.json`.

## C5 metadata check

The Roleplay-Forums dataset metadata endpoint reports 50 files totaling about
`6.17 GiB`, below the 30 GB partial-download threshold. Full one-to-one thread,
message-count, rendered-token and adult-marker checks have not yet been run.

## LVA

P2 section 2 supplies the LVA definition. LVA is computed as valid and correct
on revoke+revise items and is included in the C1 tables; latest−none is not
used as a substitute.

## GPU queue snapshot

- Q2 setting-index construction completed: 489 dev items, 25,883 user-message
  calls, 417 parse failures. Correct-pair recall `0.028`, pair precision `0.017`;
  mention false-mark rate `0.768`, keep false-mark rate `0.723`.
- Q2b assistant-history diagnostic completed: T3 keep `0.292 -> 0.875`;
  T4 keep `0.100 -> 1.000`; T6 keep `0.500 -> 1.000`. Revoke recurrence moved
  the other way for T3 `0.313 -> 0.875` and T4 `0.192 -> 0.423`; T6 revoke was
  `1.000 -> 1.000` (only 3 items).
- Q4 CICM completed: none `0.4167`, CICM-original `0.4300`, CICM-extended
  `0.4300` under the new gate.
- Q4 rewrite-auto completed: `0.4167` under the new gate, a paired difference
  of `0.0000` [−0.0449, 0.0488] versus none. There were 88 accepted-fallback
  rewrite failures among 1,539 update rewrites; failed rewrites retain the
  original update text.
