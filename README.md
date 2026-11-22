# ACL SeaHaze: write-time version arbitration in long conversations

This repository implements the P0b experiment plan for write-time version
arbitration in long conversations. The method recursively writes each dialogue
session into MLP down-projection patches, with directional forgetting used to
overwrite repeatedly touched state directions while retaining unrelated
history.

The first run is intentionally staged:

1. Stage A tests whether full-context mistakes have enough headroom.
2. Stage B reproduces the official PatchKV owner and tests transfer.
3. Stage C tests whether an old state in a patch is easier to overwrite than
   old and new states competing in context.
4. Stage D compares six recursive estimators and five non-patch controls.

A failed gate stops the pipeline. Smoke success is an execution check, not
paper evidence.

Every code change is committed locally before a run. Stage result notes include
the exact commit. The runner selects whichever of GPU0/GPU1 is free; if only
one is free, stages run serially in A -> B -> C -> D order.

## Layout

- `src/seahaze/`: implementation.
- `experiments/configs/`: frozen experiment configurations.
- `experiments/suites/`: reproducible command collections.
- `scripts/`: thin entrypoints for data preparation and Pro6000 operations.
- `docs/project/`: problem, blueprint, gates, assets, and Pro6000 contract.
- `tests/`: CPU and synthetic checks.

## Local checks

```bash
uv run --extra dev pytest
uv run seahaze doctor
```

## Pro6000

Machine-specific values are supplied through environment variables and are not
tracked. The remote contract in `docs/project/PRO6000_PROJECT_CONTRACT.md`
controls storage, GPU allocation, downloads, smoke runs, and formal runs.
Code lives at `/home/wml/Yuli/ACL_SeaHaze`; models are staged under the project
root and published as immutable versions under `/data/yuli/weights`.

The shared host is never shut down by this project.
