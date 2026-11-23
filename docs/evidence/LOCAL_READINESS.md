# Local And Pro6000 Readiness

Date: 2026-11-22

## Local verification

- Python: 3.12.16
- PyTorch: 2.6.0 (CPU on macOS)
- Transformers: 4.57.1
- Tests: 20 passed
- Ruff, compileall, workspace validation, and portable-path scan passed
- Directional estimator toy test: four of four assertions passed
- Tiny-model zero-patch hook identity: passed
- Tiny-model candidate-score alignment: passed
- Stage A tiny-model smoke: passed

## Pro6000 setup

- Python: 3.10.12
- PyTorch: 2.6.0+cu124
- Transformers: 4.57.1
- Datasets: 4.4.1
- Accelerate: 1.12.0
- Remote tests after the previous pre-run changes: 15 passed; the latest
  Batch-1-only changes are not yet synced or run remotely.
- Remote Ruff and estimator toy checks: passed
- Official PatchKV commit:
  `fd9f49063b905aea22b2d6d3cc429795fd1bea5b`
- Official `RidgeAccumulator` import: passed
- Four pinned datasets: downloaded, parsed, hashed, and published to raw
- Qwen3-4B and Qwen3-8B: downloaded, hashed, and published to shared weights
- Code working-tree manifest and Git commit match between local and remote

## Experiment boundary

- Stage A/B/C/D experiments: not started
- Model forward passes on GPU: not started
- Smoke research run: not started
- No shared-host shutdown, process kill, or route/host modification

Experiment execution still requires explicit user approval.

The latest Batch-1 changes add ritual-rule construction, no-prior main-method
selection, gray-zone transition, first-batch D controls, shared-GPU headroom
scheduling, and two new preflight checks. They are implemented and tested
locally but are not yet synced to Pro6000.
