# P1 ReSet CPU diagnostics

Date: 2026-12-07

Full machine-readable cells:

`runs/p1/diagnostics/cpu_diagnostics.json`

No private response, prompt, update, target or judge text is included.

## Measurable types

Rule used: Qwen none on keep items, gated correctness >= 80%.

| Type | n | Raw | Gated | Measurable |
|---|---:|---:|---:|---|
| T1 | 16 | 1.000 | 1.000 | yes |
| T2 | 12 | 0.500 | 0.500 | no |
| T3 | 24 | 0.292 | 0.292 | no |
| T4 | 10 | 0.100 | 0.100 | no |
| T5 | 7 | 0.000 | 0.000 | no |
| T6 | 8 | 0.375 | 0.375 | no |
| T8 | 42 | 1.000 | 0.000 | no |

Only T1 is measurable under the frozen gate. T8 is unmeasurable because one-word
answers fail the four-word validity gate.

## S5 measurable subset

Only T1, n=101.

| Model | None | Latest |
|---|---:|---:|
| Qwen | 0.673 | 0.663 |
| Gemma | 0.713 | 0.713 |
| Mistral | 0.555 | 0.535 |

## S5 explicit-correct overlap

The explicit-correct subset comes from S6b explicit rows because S5 did not run
explicit. Intersection with S5 is 106 items per model.

| Model | None | Latest |
|---|---:|---:|
| Qwen | 0.726 | 0.755 |
| Gemma | 0.755 | 0.764 |
| Mistral | 0.547 | 0.547 |

## S6b overall

| Condition | n | Raw | Gated |
|---|---:|---:|---:|
| none | 300 | 0.423 | 0.327 |
| latest | 300 | 0.443 | 0.333 |
| explicit | 300 | 0.450 | 0.353 |
| ledger | 300 | 0.487 | 0.397 |
| v4-auto | 300 | 0.460 | 0.350 |
| v4-given | 300 | 0.563 | 0.460 |
| VS-inf | 300 | 0.443 | 0.343 |
| InstABoost-auto | 300 | 0.447 | 0.343 |

## S6b measurable subset

Only T1, n=60.

| Condition | Gated |
|---|---:|
| none | 0.533 |
| latest | 0.533 |
| explicit | 0.533 |
| ledger | 0.583 |
| v4-auto | 0.467 |
| v4-given | 0.783 |
| VS-inf | 0.483 |
| InstABoost-auto | 0.517 |

## S6b explicit-correct subset

Explicit-correct items: n=106.

| Condition | Gated |
|---|---:|
| none | 0.925 |
| latest | 0.755 |
| explicit | 1.000 |
| ledger | 0.783 |
| v4-auto | 0.736 |
| v4-given | 0.962 |
| VS-inf | 0.717 |
| InstABoost-auto | 0.906 |

## v4 detection by type

| Type | Items | With detection | Item rate | Changed exact pair |
|---|---:|---:|---:|---:|
| T1 | 60 | 51 | 0.850 | 11/25 |
| T2 | 40 | 33 | 0.825 | 7/22 |
| T3 | 52 | 43 | 0.827 | 4/26 |
| T4 | 49 | 38 | 0.776 | 3/26 |
| T5 | 26 | 20 | 0.769 | 0/9 |
| T6 | 21 | 15 | 0.714 | 4/13 |
| T8 | 52 | 42 | 0.808 | 14/26 |

## Dev construction funnel

| Stage | Count |
|---|---:|
| PIPPA records | 16,832 |
| Eligible | 2,225 |
| Previously used | 504 |
| Unused eligible | 1,721 |
| Dev / sealed | 372 / 1,349 |
| Built items v3 | 1,206 |
| Placeholder updates | 574 |
| Resolved placeholders | 266 |
| Items after generation | 602 |
| Base-rate cells / flagged | 33 / 5 |
| Items retained after base-rate screen | 489 |
| Final demo | 189 |

The dev gate fails because 489 < 1,200.

## S5 twin difference

Positive means the explicit L0 twin scores higher than the original ambiguous item.

| Model | Condition | n | Mean twin difference |
|---|---|---:|---:|
| Qwen | none | 40 | +0.025 |
| Qwen | latest | 40 | +0.025 |
| Gemma | none | 40 | +0.100 |
| Gemma | latest | 40 | +0.100 |
| Mistral | none | 40 | +0.025 |
| Mistral | latest | 40 | +0.075 |

Per-type/operation/ambiguity twin cells are in the JSON artifact.

## LVA

Status: `NOT_COMPUTED_MISSING_DESIGN_FRAMEWORK_S6`.

The design framework v1 file and its section 6 could not be found in the
repository, Git history, searchable attachments or downloads. No substitute
formula was used.
