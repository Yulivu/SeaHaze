# Experiment Tracker

Status: pre-run, no Stage A-D evidence.

| Block | Status | Commit | GPU | Output | Gate |
|---|---|---|---|---|---|
| Setup and asset verification | complete | `538e772` | none | setup report | verified |
| Batch 1 Stage A + refusal + rituals | not started | TBD | allowed GPU with 24GB headroom | `runs/stage_a/<run-id>/` | A |
| Batch 1 B2 + 20 SQuAD checks | not started | TBD | second allowed GPU or serial | `runs/stage_b/<run-id>/` | B |
| Batch 1 B3/C | not started | TBD | allowed GPU(s) | `runs/stage_c/<run-id>/` | C |
| Batch 1 D: 18 ritual, settings 1/3/6 | not started | TBD | allowed GPU(s) | `runs/stage_d/<run-id>/` | D-R |
| Batch 2: B1/MAB/knowledge/PIPPA/settings 2+4 | blocked | TBD | later | later | later |

No row after setup may be marked complete without a result note containing the
run commit, model, environment, source counts, and gate output.
