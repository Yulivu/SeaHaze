# ACL SeaHaze: write-time version arbitration in long conversations

## Problem

Long conversations append versions instead of replacing them. At inference
time, a model must decide which of several mutually incompatible states is
current, and prior evidence shows it often acts on stale state.

## Scope

This round tests four questions:

1. Does full-context reading leave measurable stale-state headroom?
2. Can the official PatchKV implementation be reproduced and transferred?
3. Is old state in a patch easier to overwrite with new state in context than
   old and new state both in context?
4. Does recursive session-by-session writing with directional forgetting beat
   the six prescribed alternatives?

The method claim is allowed only if A, B, C, and D gates pass in order. This
round is not evidence for general long-conversation competence, closed-model
behavior, or arbitrary model families.

## Primary sources

- LongMemEval cleaned: knowledge-update questions, oracle and 115K histories.
- MemoryAgentBench: FactConsolidation single-hop, shortest length.
- PIPPA deduplicated: state-change location and time questions.
- Triggered ritual-rule source derived from PIPPA: 60 conversations, two ritual
  types by three arrangements, with fixed-system-prompt controls.
- SQuAD: owner reproduction and transfer only.
- PatchKV official code: `cusasak/PatchKV`, commit pinned in the project
  configuration.
