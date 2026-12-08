# P3 status

Updated: 2026-12-08, post-09:00 checkpoint

- Done: vLLM and HF passed smoke; dev-v2 built and structurally checked.
- Done: 1,206 dev-v2 items; 352 changed histories, 854 unchanged.
- Done: dev-v2 S6b D-1 detection, 128 items / 12,946 candidate pairs.
- Done: dev-v2 S6b HF, 768 rows. `none` rose from v1 `0.3672` to v2
  `0.4609`; explicit `0.5312`; v4-given `0.6094`.
- Done: dev-v2 all 177 changed dev items: HF 1,062 rows and Qwen
  none/latest 354 rows.
- Done: paired detector failed its gate: strict recall `0.0868`,
  precision `0.0682`; v4-pair is not run.
- Done: D-1 K=4/K=8. Recall `0.2114/0.3003`; both K v4-auto target
  scores are `0.4467`.
- Done: C on S6b. ledger `0.5100`; both ledger amplifications `0.5133`;
  ledger+v4 `0.5100`; v4-auto `0.4367`.
- Running: C on remaining 189 dev items.
- Running: Gemma none/latest on the 177 changed dev-v2 histories; Mistral
  follows automatically.
- Next: finish C-rest and Gemma/Mistral, write decision package #2, then
  start second tier.
- Later queue: second-tier all-dev baselines, S11b, S12 whole-rule, v2 key
  comparisons; then third-tier diagnostics/F2/F2b/C5/Q8/F1/F3/F4.
- GPU1: active vLLM + HF queue; disk remains at 10%.
- Disk `/data`: 10% used, approximately 2.8 TiB free.
- API: forbidden for P3; no calls made.
- Watchdog: hourly heartbeat active.

