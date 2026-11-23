# Batch 1 Progress

Date: 2026-11-24

## Completed evidence

- Stage A refusal check: 2/50, rate `0.04`; primary model retained.
- Stage A source gates:
  - knowledge update oracle: effective 31, stale rate `0.25`
  - knowledge update short distractor: effective 30, stale rate `0.2333`
  - PIPPA state: effective 25, stale rate `0.32`
  - ritual rules: effective 55, full-context error rate `0.6182`
- All four sources are headroom; none is gray.
- B2 official/SeaHaze solver equivalence: 36/36 layers passed,
  max relative error `2.97e-4`.
- SQuAD20 no-cache check: 20 contexts completed; mean patch log-probability
  delta `+5.6874`.
- Batch-1 prepared questions: 206 total.

## B3 process disposition

The pre-supplement B3 process was stopped after 4:54:22. It had produced
`refusal_check.json`, but no B3 CSV or patch files. The process was terminated
with a confirmed project PID; it was not preempted by another user.

At observation, `ps` reported process CPU approximately `99.9%` and
`nvidia-smi` reported GPU utilization `100%`. The CPU figure was one aggregate
process percentage, not a claim that every physical CPU core was saturated.

## Fast-path status

The independent old/fast equivalence check failed:

- knowledge update short distractor: max layer relative error `0.1775`,
  m difference `-3.5144 nat`
- ritual rule: max layer relative error `0.2059`,
  m difference `+0.5189 nat`

The fast path is not accepted and formal B3 has not been restarted.

## Next gate

Fix the fast incremental layer-state propagation until both short histories
meet the required relative error `< 1e-3` and m difference `< 0.02 nat`.
Then run the timing breakdown and restart Batch 1 B3.
