# ACL_SeaHaze P14b reproduction package (2026-12-16)

This package is a controlled private research snapshot of the current valid
P14b assets. It contains code history, aggregate reports, per-row private
results, the packaged demo input, and the environment manifest. It does **not**
contain model weights, credentials, caches, or raw attention tensors.

The dialogue and generated text included here are private research data. Do not
publish, commit, or redistribute them as a public dataset.

## Contents

- `source/ACL_SeaHaze.bundle` — complete Git bundle of `main` at the package
  commit (`source/ACL_SeaHaze.commit` records the commit id).
- `runs/` — packaged private result rows and aggregate reports for the current
  valid dev3 / core3 / expanded new-item assets.
- `demo/items_private.json` — 20-item deterministic demo set (2 items per
  `reset_type × operation` cell) from the core3 main table.
- `demo/expected_main_table.json` — saved main-table flags/totals for the same
  20 items, used only to compare after the fresh run.
- `environment/pip-freeze.txt` and `environment/RUNTIME.txt` — recorded Python
  and GPU runtime.
- `REPRODUCTION.md` — restore, official-protocol demo command, and the
  table-to-command map.

## Frozen boundaries

- Do not change v4, prompts, conditions, thresholds, seeds, or the
  `v1-maxnorm` weighting while reproducing the saved results.
- The official evaluation protocol is: model chat template, greedy decoding,
  thinking disabled in the chat template, and a 64-token generation budget.
  Task 4 demo follows that protocol. Historical row files record their own
  `max_new_tokens` (256); see `REPRODUCTION.md` for the exact distinction.
- Sealed private question files and sealed row-level outputs are not included
  in this package.
- Keep `demo` output rows under a private output directory; reports contain
  aggregate counts only.
