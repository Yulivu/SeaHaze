# P1 ReSet Offline Implementation

Date: 2026-12-06

Taskbook:

`docs/project/P1_ReSet_第一周总任务书_20261207.md`

Live execution record:

`docs/project/P1_RESET_STATUS_20261207.md`

Aggregate S8 report:

`docs/project/P1_RESET_S8_20261207.md`

This note records what is code-ready before the GPU machine is available.
Nothing here authorizes an external API call or a GPU run.

## Implemented

The new implementation lives in `src/seahaze/reset/` and does not depend on the
historical supplement runner state.

- `checks.py`: normalization, phrase/name/start checks, lowercase, language,
  word limit, banned word, value match, universal validity gate, operation
  scoring with raw and gated outcomes.
- `metrics.py`: bootstrap intervals by base dialogue, paired differences,
  dimension summaries, invalid reason counts, agreement checks, Fleiss kappa,
  AUC, and twin differences.
- `api.py`: provider-independent OpenAI-compatible runner, fake provider,
  empty/filter/refusal/error statuses, usage accounting, latest-instruction
  adapter, and external-call protection.
- `sampling.py`: deterministic stable split, stratified S1 selection, none/
  latest job expansion, token estimate, dialogue eligibility, and demo
  selection.
- `mining.py`: S2 candidate regexes, strict classification prompt/parser,
  distribution aggregation, lag quantiles, synthetic-review sampling, and
  T1-T8 weight recommendation.
- `phrases.py`: phrase-table structure checks, pairwise substring checks,
  PIPPA occurrence audit, and draft loading.
- `construction.py`: R=1/4/8 schedule, operation sampling, ambiguity sampling,
  setting/update positions, history injection, event indices, and twins.
- `items.py`: typed probe item construction for T1-T8, L0 updates, placeholders
  for generated updates, explicit-twin items, probe positions, and given
  setting/update message indices.
- `baseline.py`: removes all setting/update events and builds no-setting probe
  jobs for the 10 percent base-rate screen.
- `updates.py`: vague-update generation prompts, program checks, and placeholder
  replacement.
- `dialogues.py`: source-dialogue eligibility and 8K/16K/32K history buckets.
- `contexts.py`: reads maximum-context metadata without loading model weights.
- `gates.py`: S4, S6a, S9, and measurable-type script gates.
- `realism.py`: sentence-embedding logistic-regression authenticity AUC with no
  sklearn dependency.
- `runner.py`: local vLLM provider, chat-template prompt expansion, deterministic
  generation, and behavior condition expansion.
- `conditions.py`: none/latest/explicit/ledger condition adapters and given
  message positions.
- `ledger.py`: Mem0-style standing-setting ledger prompt, strict JSON parser,
  incremental ledger construction, and injected ledger system prompt.
- `judges.py`: cross-family judge prompt and two-vote acceptance logic.
- `evaluation.py`: attaches raw/gated checks to response rows and excludes model
  error/empty/filtered/refusal responses from correctness.
- `report.py`: aggregate-only Markdown table rendering that rejects private
  fields.

## Runnable Offline Commands

```bash
# Structural phrase-table build and audit.
.venv/bin/python scripts/reset_build_phrase_table.py \
  --out data/reset/phrase_table_draft_v1.json
.venv/bin/python scripts/reset_s3_phrase_audit.py \
  --table data/reset/phrase_table_draft_v1.json \
  --pippa /path/to/pippa_deduped.jsonl \
  --out /path/to/phrase_audit.json

# S2 candidate mining, before model classification.
.venv/bin/python scripts/reset_s2_mine.py \
  --pippa /path/to/pippa_deduped.jsonl \
  --out /path/to/s2

# S1 120-item none/latest API jobs.
.venv/bin/python scripts/reset_s1_prepare.py \
  --items /path/to/s31_items-v1.jsonl \
  --out /path/to/s1

# S4 source-dialogue filtering and stable dev/sealed split.
.venv/bin/python scripts/reset_s4_select.py \
  --pippa /path/to/pippa_deduped.jsonl \
  --tokenizer /path/to/model \
  --out /path/to/s4/select \
  --exclude-root /path/to/all/prior/run/roots

# Build typed probe items from selected dev dialogues.
.venv/bin/python scripts/reset_s4_build_items.py \
  --dev /path/to/s4/select/dev_private.jsonl \
  --table data/reset/phrase_table_draft_v1.json \
  --tokenizer /path/to/model \
  --out /path/to/s4/items

# Generate ambiguous updates and enforce the program checks.
.venv/bin/python scripts/reset_s4_generate_updates.py \
  --items /path/to/s4/items/reset_items_private.jsonl \
  --model /path/to/model \
  --out /path/to/s4/updates \
  --execute   # requires RESET_ALLOW_LOCAL_MODEL=1

# Run the no-setting 30-per-cell base-rate screen.
.venv/bin/python scripts/reset_s4_base_rate.py \
  --items /path/to/s4/updates/reset_items_generated_private.jsonl \
  --model /path/to/model \
  --out /path/to/s4/base-rate \
  --execute   # requires RESET_ALLOW_LOCAL_MODEL=1

# Local vLLM none/latest behavior run and scoring.
.venv/bin/python scripts/reset_s5_run.py \
  --items /path/to/s4/updates/reset_items_generated_private.jsonl \
  --model /path/to/model \
  --out /path/to/s5/none-latest \
  --execute   # requires RESET_ALLOW_LOCAL_MODEL=1
.venv/bin/python scripts/reset_s5_score.py \
  --items /path/to/s4/updates/reset_items_generated_private.jsonl \
  --responses /path/to/s5/none-latest/behavior_rows_private.jsonl \
  --out /path/to/s5/scored

# Ledger-auto condition and HF v4-given probe.
.venv/bin/python scripts/reset_s6_ledger_run.py \
  --items /path/to/s4/updates/reset_items_generated_private.jsonl \
  --model /path/to/model \
  --out /path/to/s6/ledger \
  --execute   # requires RESET_ALLOW_LOCAL_MODEL=1
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/reset_s6_given_run.py \
  --items /path/to/s4/updates/reset_items_generated_private.jsonl \
  --model /path/to/model \
  --out /path/to/s6/given \
  --execute   # requires RESET_ALLOW_LOCAL_MODEL=1
```

## Explicit Execution Gates

Model-running scripts refuse to start unless both conditions are true:

- command line includes `--execute`;
- environment contains `RESET_ALLOW_LOCAL_MODEL=1` for local vLLM or
  `RESET_API_ALLOW_EXTERNAL=1` for an external API.

External API scripts never print the key. Configuration is read from
`RESET_API_MODEL`, `RESET_API_BASE_URL`, and `RESET_API_KEY`.

## Tomorrow's Fast Path

1. Recover the package and run `scripts/reset_s0_precheck.py`.
2. Install pytest and run the full local test suite.
3. Run the S34 recovery self-check on GPU1.
4. Start model downloads and vLLM smoke tests in the background.
5. While models load, run S2 candidate mining and S3 phrase-table PIPPA audit.
6. Fill the phrase table audit issues before constructing any benchmark items.
7. Run S1 prepare only. Do not call an external API until yuli explicitly says
   to start.
8. Run S4a line-through on 30 items before S4b.
9. Generate ambiguous updates and run the no-setting base-rate screen before
   treating a cell as measurable.
10. Run ledger-auto and v4-given as separate guarded HF/vLLM processes; never
    overlap them with another large model process on GPU1.

## Machine-Dependent Pieces Left

- S0 exact model repository revisions and max-context metadata.
- S2 Qwen classification execution through vLLM.
- PIPPA leakage audit and finalization of the phrase table.
- S4 Qwen generation of vague updates and judge votes.
- Base-rate runs without settings.
- S5/S6/S7 model and method execution.
- S6 frozen D-1 automatic detection on the new item schema. The given-position
  HF v4 adapter is implemented, but automatic detection still needs the machine
  run and a first-item integration check.
- S8 report assembly from real metric files.

## Deviations To Resolve At Machine Start

- The referenced design-framework v1 file is not present in the repository.
  T4 is provisionally interpreted as the all-lowercase format setting. Confirm
  this against the planning document before freezing benchmark construction.
- The S3 validity gate follows the taskbook's text-based definition: at least
  four normalized words, no 3-word sequence repeated at least four times, no
  dominant word at 40% or more once there are 20 words, and no refusal prefix.
  The older `s33_common.degenerate` function uses token IDs and a different
  4-token/3-repeat rule; it is not reused because API and local models must share
  one text-only gate.
- The phrase table is structurally complete but is not final until audited
  against the full frozen PIPPA file.
