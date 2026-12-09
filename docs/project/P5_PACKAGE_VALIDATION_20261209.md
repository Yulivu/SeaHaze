# P5 reproduction package validation

Date: 2026-12-09. Aggregate checks only; no private text is included.

## Clean package

- Archive bytes: 67,460,274.
- Uncompressed package: about 415 MiB.
- Files: 5,473.
- Manifest rows: 5,473.
- Git, pytest, Ruff, and Python cache directories: 0.
- Sensitive-name path hits: 0.
- Archive mode: 0600. Staging directory mode: 0700.

The first package was preserved but excluded from delivery because it included
clean-demo copies and cache directories. The clean package rebuilds the package
tree with those paths excluded.

## Restore and demo

- The clean archive was extracted into a new directory.
- The source bundle verified and cloned successfully.
- The saved 200-item demo and 400 API rows were restored.
- Rebuilt demo aggregates matched the delivered report for 8/8
  source-condition values.
- Fourteen targeted tests passed.

No model execution, network API call, v4 change, tag change, or checksum
calculation was performed during package validation.

## Addendum package

- Archive bytes: 119,782,868.
- Uncompressed bytes: 713,569,122.
- Files and manifest rows: 8,523.
- Cache directories: 0.
- Saved demo aggregate: 8/8 matched from a fresh extraction.
- Targeted tests: 18/18 passed.

The previous 67,460,274-byte clean package remains preserved. The addendum
package adds the repaired ledger run, design filtering, original-history base
rates, valid same-run reproduction, and corrected core checks.
