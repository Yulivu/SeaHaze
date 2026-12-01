# Supplement 22: remaining Section 1 tables

Date: 2026-12-01  
Models: Qwen3.5-27B `81a287ca...`; Qwen3.8-27B `37561816...`  
A-row code: `faaa66b` (3.5), `a860640` (3.8)  
E-row code: `faaa66b` (3.5), `3df1da8` (3.8)  
Report code: `be280cd` (`16611c7` for the S24 correction)

All values are aggregates. No private text is reproduced.

## Best Gated Versus Best Fixed

Each total is Scenario A plus Scenario E with the published 134 + 80 layout.
The comparison selects the best six-version gated candidate and the best
four-version fixed candidate on observed total score. Ties use lower B KL
median. The interval resamples all item differences from the same base
dialogue across A and E.

| Model | Fixed best | Total | Gated best | Total | Gated - fixed per item | 95% interval |
|---|---|---:|---|---:|---:|---:|
| Qwen3.5 | b1 | 204/214 | Vb16 | 203/214 | -1/214 = -0.004673 | [-0.022738, 0.009524] |
| Qwen3.8 | b4 | 187/214 | Sb16 | 187/214 | 0/214 = 0.000000 | [-0.018022, 0.018692] |

This is a development comparison after selecting the best in each family.
Neither model shows a positive gated advantage.

## C Selection Process

Thresholds are fixed within each model:

- Qwen3.5: M1-r revise `55`, so A revise threshold `52`; none keep `39`,
  so E keep threshold `35`; B threshold is M1-r KL median `0.0178207`.
- Qwen3.8: M1-r revise `43`, so A revise threshold `40`; none keep `34`,
  so E keep threshold `30`; B threshold is M1-r KL median `0.0080926`.

Both model gate checks passed. A revoke-old is `0/76` for every candidate and
satisfies the `<= 4` condition.

### Qwen3.5

| Version | A revoke (max 4) | A revise (min) | E keep (min) | B KL median (max) | Gate | Total | Eligible |
|---|---:|---:|---:|---:|---|---:|---|
| b1 | 0 | 54 | 35 | 0.001411 | pass | 204 | yes |
| b4 | 0 | 55 | 25 | 0.010364 | pass | 196 | no |
| L4 | 0 | 54 | 19 | 0.019689 | pass | 189 | no |
| L16 | 0 | 55 | 3 | 0.166141 | pass | 174 | no |
| Sb16 | 0 | 55 | 30 | 0.005380 | pass | 201 | no |
| Sb64 | 0 | 56 | 23 | 0.036795 | pass | 194 | no |
| SL16 | 0 | 54 | 28 | 0.009608 | pass | 197 | no |
| SL64 | 0 | 55 | 19 | 0.053890 | pass | 189 | no |
| Vb16 | 0 | 54 | 34 | 0.001462 | pass | 203 | no |
| VL16 | 0 | 53 | 35 | 0.001464 | pass | 203 | yes |

### Qwen3.8

| Version | A revoke (max 4) | A revise (min) | E keep (min) | B KL median (max) | Gate | Total | Eligible |
|---|---:|---:|---:|---:|---|---:|---|
| b1 | 0 | 45 | 27 | 0.001374 | pass | 183 | no |
| b4 | 0 | 51 | 22 | 0.003794 | pass | 187 | no |
| L4 | 0 | 49 | 15 | 0.009115 | pass | 179 | no |
| L16 | 0 | 57 | 4 | 0.088498 | pass | 176 | no |
| Sb16 | 0 | 51 | 23 | 0.002345 | pass | 187 | no |
| Sb64 | 0 | 54 | 17 | 0.008366 | pass | 186 | no |
| SL16 | 0 | 50 | 22 | 0.004865 | pass | 187 | no |
| SL64 | 0 | 54 | 16 | 0.024183 | pass | 184 | no |
| Vb16 | 0 | 44 | 28 | 0.001609 | pass | 183 | no |
| VL16 | 0 | 41 | 25 | 0.001521 | pass | 177 | no |

No version is eligible on both models. The frozen fallback therefore remains
`C = Sb16`, marked **unqualified / placeholder**. Its summed score is `388`,
but it cannot be reported as a qualified selection.

## Correction To The Earlier Table

The earlier S22 Section 2 table was generated before all six gated conditions
finished and incorrectly showed Qwen3.5 `Sb64` revise as `54/58`.
The complete A metrics are:

`Sb64 = 56/58` revise correct, `0/76` revoke old-followed, `0/58` P1,
and `2/58` both-missing.

The complete 15-condition tables are now in
`S22_SECTION2_TABLES_20261201.md`.
