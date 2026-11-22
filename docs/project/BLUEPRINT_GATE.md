# Blueprint Gate

Status: `conditional`

## Passed

- The taskbook fixes the problem, models, data, estimator, controls, and
  decision rules.
- The primary and owner models are public and available on Hugging Face.
- The official PatchKV revision and implementation details are audited.
- The directional estimator passes its CPU synthetic test.
- Stale-answer extraction and leakage filtering have deterministic validation
  conditions.

## Conditions before formal evidence

- Run all local unit, syntax, and portability checks.
- Obtain explicit approval for the Pro6000 project contract.
- Verify the exact Hugging Face revisions and checksums before publishing raw
  datasets.
- Run GPU smoke tasks and all model-dependent self-checks.
- Confirm that the official PatchKV implementation can run with the pinned
  environment.

Formal results remain blocked until these conditions are satisfied.
