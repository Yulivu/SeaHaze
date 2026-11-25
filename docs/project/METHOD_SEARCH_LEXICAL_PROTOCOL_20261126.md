# Lexical-candidate localization protocol

Date: 2026-11-26. This is a bounded exploratory follow-up to the failed r3
localization gate; it is not a formal experiment or a novelty claim. It uses
the existing fixed 30-development/25-reserve split. The reserve remains
unopened until the final development version passes the localization gate.

## Development-only rationale

On the fixed 20 changed development bases, an offline CPU diagnostic found the
gold update among the five most recent user messages containing a lexical
revision cue in 17/20 bases. The latest user message alone covered 0/20. The
cue scan also triggered on all 10 hold bases, so it is only a high-recall
candidate generator and must not itself cause an intervention. Separately,
BM25 top-1 retrieved the gold old message in 19/20 development cases when
queried with the gold update; this is an oracle-conditioned component result,
not end-to-end evidence. No conversation text or model generations were saved
or emitted by these diagnostics.

## Frozen inference

1. Read only chronological user messages and their indices. Match the fixed
   case-insensitive cue list in code (`actually`, `instead`, `from now on`,
   `going forward`, `no longer`, `do not`, `stop`, `cancel`, `withdraw`,
   `revoke`, `replace`, `update`, `change`, `new rule`, `new preference`,
   `forget`, `rather than`, `switch to`, plus the listed Chinese equivalents).
   Select at most the five most recent matching messages; do not use labels,
   notes, questions, answers, or assistant messages.
2. For every selected candidate, retrieve exactly one strictly earlier user
   message by the existing fixed BM25 tokenizer/ranker. Ask the final frozen
   Qwen3-8B v2 pairwise prompt for exactly `MODIFY`, `WITHDRAW`, or `NONE`; only
   the first two labels create a link. No confidence threshold, marker tuning,
   or reserve-driven change is allowed.
3. Keep all calls greedy, bf16, `sdpa`; fail closed on token overflow or invalid
   relation output. Do not score answers in this localization-only run.

## One bounded prompt refinement

Lexical v1 completed on development: 30/30 structurally valid, 17/20 correct
pairs, pair precision 0.63, recall 0.85, and 4/10 hold false-trigger bases.
It failed the frozen gate. CPU-only re-filtering of those already generated
links showed that restricting to the latest 1 cue reduced hold false triggers
to 1/10 but left recall at 6/20; the latest 4 cues reached 14/20 correct but
still had 4/10 hold false-trigger bases. Thus changing the window alone did
not meet both criteria.

Following the user's explicit instruction to improve the recognizer on the
development set before freezing, one and only one v2 is permitted. It keeps
the cue list, latest-five candidate window, BM25 top-1, model, and thresholds
unchanged; only the pairwise instruction is tightened to require a clear,
direct change to the same standing state and to reject discussion, hypotheticals,
quotes, examples, one-time requests, and mere topic/cue overlap. Run v2 once on
the same 30 development bases. If it fails any gate below, stop: no more prompt,
window, threshold, or method variants and do not inspect the reserve. If it
passes, that exact v2 commit and configuration are frozen before one reserve
evaluation.

## Evaluation and stop gates

- Run all 30 fixed development bases first. The final v2 must yield 30/30 structurally valid,
  at least 14/20 correct update-old-relation pairs, pair precision and recall
  each at least 0.70, and at most 1/10 hold-base false triggers. A failure
  closes this route; do not inspect the reserve or create another variant.
- Only after that pass, run the frozen code once on all 25 reserve bases. Report
  all 18 changed and 7 hold bases, pair metrics, old-message set metrics, the
  cached legacy detector on the same IDs, and the unfiltered BM25 top-1
  candidate baseline. For an exploratory positive signal require 25/25 valid,
  at least 13/18 correct pairs, precision and recall each at least 0.70,
  at most 1/7 hold false triggers, and higher old-message-set F1 than both
  same-sample baselines (cached legacy detector and unfiltered BM25 top-1).
  Even a pass is only an internal replication on previously
  observed data, not an independent test or formal evidence.
- Never run answer scoring or touch other reserve data as part of this step.
  Preserve all outputs; write only under the project data root. Use only the
  authorized B300 GPU1 UUID and `sdpa`, stop at 2026-11-26 10:30 CST or the
  existing 10-GPU-hour ceiling, whichever comes first.
