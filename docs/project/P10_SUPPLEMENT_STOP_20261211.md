# P10 one-off supplement: stopped

- The core attention-head capture stopped at 949 of 1,305 histories after three
  identical `invalid history chunk` errors. No heads were selected; the new dev
  pass and supplement report were not run.
- A one-character user message matched an earlier chat-template delimiter
  rather than its own content. Message-span parsing now searches only inside
  each rendered turn.
- A read-only character-span audit found no such misalignment in the 949
  completed core histories or the 336 original dev histories. The completed
  private rows and all logs remain intact.
- The pipeline and hourly heartbeat are stopped under the three-error rule.
  The parsing fix is covered by synthetic CPU tests; the stopped capture has
  not been restarted.
