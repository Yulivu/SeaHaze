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
Qwen3.5-27B results. Their model labels are incorrect, but the results
themselves remain valid Qwen3.5-27B evidence.

## Status Of Existing Results

Treat all S20 and S20-addendum model-dependent results as:

`QWEN3_5_RESULTS_RELABEL_ONLY`

This applies to:

- Original Supplement 20 Parts A/B/C
- S20 addendum Part 2 probes
- S20 addendum Part 3 partial execution

The rows remain valid Qwen3.5-27B rows and may be used as frozen Qwen3.5
evidence. They must not be relabelled as Qwen3.8 evidence. New runs on the same
Qwen3.5-27B revision may use them only where Supplement 21 explicitly permits
cross-run reuse.

## Correct Target

The main model for Supplement 21 and all 27B work except its Section 9 is:

- Repository: `Qwen/Qwen3.5-27B`
- Revision: `81a287ca484a5e71148f5beb7f367bb5286d70f9`
- Local path:
  `/data/yuli/models/qwen3.5-27b/81a287ca484a5e71148f5beb7f367bb5286d70f9`

Qwen3.8-27B is used only in Supplement 21 Section 9:

- Repository: `Qwen/Qwen3.8-27B`
- Revision: `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
- Local path:
  `/data/yuli/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0`

## Required Rerun

All Supplement 21 paired comparisons are run in the new same-process execution.
Qwen3.5 rows from 11-28 are frozen references and are not mixed into new paired
comparisons. Qwen3.5 and Qwen3.8 rows are never paired across models.
