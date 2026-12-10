# P8 status

Updated: 2026-12-10, live cross-family checkpoint

## A

- A1/A2 Qwen completed on 489 items / 336 histories before design filtering.
- A1: recall `0.0079`, precision `0.4737`, false mark `0.0336`, parse
  failures `267/336`; gate failed.
- A2: recall `0.0349`, precision `0.0751`, false mark `0.4790`, parse
  failures `0/2,643`; gate failed.
- A3 model: `Qwen/Qwen3-Next-80B-A3B-Instruct`, revision
  `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`.
- A3 A1: recall `0`, parse failures `336/336`; gate failed.
- A3 A2: recall `0.1342`, precision `0.0560`, false mark `1.0`, parse
  failures `36/2,654`; gate failed.
- No variant passed. A4 is `NOT_RUN_GATE_FAILED`.
- Detailed table: `docs/project/P8_A_DETECTION_20261210.md`.

## B

- Mistral and Gemma generic HF attention runtimes loaded successfully.
- Mistral unchanged-output check: `8/8` token IDs equal.
- Mistral single-item six-condition smoke passed.
- Gemma single-item six-condition smoke passed with per-layer KV-head
  mapping.
- Full 489-item runs are in progress for both models.

## D

- CPU curves completed on 720 eligible changed rows after excluding
  design-invalid cells.
- Output: `docs/project/P8_CURVES_20261210.md`.

## Not run

- C waits for cross-family runs.
- A4 waits on a passing A gate and is not authorized to run after all failures.

## GPU1

- Only GPU1 is used. The pre-existing unrelated GPU1 process is left untouched.
