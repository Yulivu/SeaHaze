# P3 final summary

Date: 2026-12-08

## Coverage

Completed:

- dev-v2 construction, unit tests and structural checks
- A on S6b and the remaining changed dev histories
- paired detector B, re-pairing B2 and Gemma stage-B B4
- rank/score diagnostics B3
- D-1 K=4/8 scan and both v4-auto conditions
- ledger amplification C on all dev
- all-dev baseline supplement for CICM, rewrite, VS-inf, InstABoost and
  V-Steer-given
- S11, S11b, S12 value-span and whole-rule-span
- dev-v2 V-Steer, v4-given and InstABoost
- update-generation failure diagnosis and one prompt repair

Not run:

- F2 core/F2b/F1/F3/F4 and expanded C5. The unattended window exceeded 10 hours
  before these fill-in jobs could start.
- Every index-based condition remains `SKIPPED_INDEX_UNRELIABLE`.
- v4-pair was not run because no detector passed the frozen gate.

## Main results

All-dev 489-item target scores:

| Condition | Target |
|---|---:|
| none | .4519 |
| latest | .4683 |
| explicit | .4765 |
| ledger | .4969 |
| v4-auto | .5256 |
| v4-given | .6299 |
| CICM-original | .4724 |
| CICM-extended | .5031 |
| rewrite-auto | .4601 |
| VS-inf | .5112 |
| InstABoost | .4683 |
| V-Steer-given | .5787 |

dev-v2 measurable types are T1, T3, T4, T6 and T8. On the 177 changed histories:

| Condition | v1 | v2 |
|---|---:|---:|
| none | .4011 | .4859 |
| latest | .4181 | .4915 |
| explicit | .4520 | .5537 |
| ledger | .4520 | .4576 |
| v4-auto | .4576 | .4915 |
| v4-given | .4802 | .6271 |

Detector exact recall:

| Detector | Recall |
|---|---:|
| paired detector | .0868 |
| B2 best | .0857 |
| D-1 K=2 | .0778 |
| D-1 K=4 | .2114 |
| D-1 K=8 | .3003 |

No detector passed recall `>=.5` and precision `>=.3`.

C on all dev:

| Condition | Target |
|---|---:|
| ledger | .5153 |
| ledger+g4 | .5174 |
| ledger+g16 | .5174 |
| v4-auto | .5153 |
| ledger+v4 | .5521 |

S11b R>=4: none `.3930`; g=16 protected `.3886`; g=16 unprotected `.3799`;
g=1 both `.3755`.

S12 whole-rule span: none `.4167`, V-Steer `.5567`, v4-given `.5667`.

Update-generation diagnosis: 100 failed placeholders; baseline regeneration
48/100 valid, dominated by residual old values (51). One prompt repair raised
validity to 68/100.

## Engineering notes

- Gemma stage-B found the same 13 exact pairs as Qwen, but precision fell from
  `.0860` to `.0623`.
- Cross-run score differences are not method comparisons. Conclusions use
  same-run pairings only.
- Several OOMs were handled by reducing workers or raising the single-process
  memory budget; batch size remained 1 for HF attention runs.
- API calls: none.
- Disk usage at closure: 12%, no checkpoint or private result was deleted.

