# Experiment Tracker

Status: pre-run, no Stage A-D evidence.

| Block | Status | Commit | GPU | Output | Gate |
|---|---|---|---|---|---|
| Setup and asset verification | complete | `538e772` | none | setup report | verified |
| Stage A + refusal check | not started | TBD | first free allowed GPU | `runs/stage_a/<run-id>/` | A |
| B1 official PatchKV SQuAD | not started | TBD | second free allowed GPU or serial | `runs/stage_b/<run-id>/` | B |
| B2 equivalence/transfer | not started | TBD | same as B1 | `runs/stage_b/<run-id>/` | B |
| B3/C | not started | TBD | first free GPU(s) | `runs/stage_c/<run-id>/` | C |
| D recursive comparisons | not started | TBD | first free GPU(s) | `runs/stage_d/<run-id>/` | D |

No row after setup may be marked complete without a result note containing the
run commit, model, environment, source counts, and gate output.
