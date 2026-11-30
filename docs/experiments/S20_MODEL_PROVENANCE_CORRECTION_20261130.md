# S20 model provenance correction

Date: 2026-11-30

## Finding

The Supplement 20 reports label the model as Qwen3.8-27B, but the frozen
S19/S20 execution commands and runtime metadata point to:

`/data/yuli/models/qwen3.5-27b/81a287ca484a5e71148f5beb7f367bb5286d70f9`

The downloaded snapshot manifest identifies:

- Repository: `Qwen/Qwen3.5-27B`
- Revision: `81a287ca484a5e71148f5beb7f367bb5286d70f9`
- Architecture: `Qwen3_5ForConditionalGeneration`
- Model type: `qwen3_5`

Therefore the completed S20 and S20-addendum execution results are empirical
Qwen3.5-27B results, not Qwen3.8-27B results. Their model labels are incorrect.

## Status Of Existing Results

Treat all S20 and S20-addendum model-dependent results as:

`QWEN3_5_RUN_NOT_TARGET_MODEL`

This applies to:

- Original Supplement 20 Parts A/B/C
- S20 addendum Part 2 probes
- S20 addendum Part 3 partial execution

CPU-only counts and construction audits remain valid when they do not depend on
27B model behavior. This exception is limited to the Part 1 CPU funnel and
purely arithmetic or file-consistency checks.

Do not use these rows as Qwen3.8 evidence or pair them with future Qwen3.8 runs.

## Correct Target

The correct target model for new execution is:

- Repository: `Qwen/Qwen3.8-27B`
- Revision: `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
- Local path:
  `/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0`

## Required Rerun

Every paired comparison requiring model behavior must be rerun on Qwen3.8 in
one same-process run. No Qwen3.5 row may be reused as a paired baseline.

The Qwen3.5 model directory is retained only for audit and must not be cited as
the target model.
