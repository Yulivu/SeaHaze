# P3 status

Updated: 2026-12-08, B3/B4 and second-tier checkpoint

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
- Done: C on all 489 dev items.
- Done: v2 Qwen/Gemma/Mistral none+latest on 177 changed histories.
- Done: B3 rank/score diagnostics and B4 Gemma stage-B recheck.
- Done: second-tier rest baselines: CICM both versions, rewrite, VS-inf,
  InstABoost and V-Steer-given.
- Done: B3 rank distributions and B4 Gemma stage-B recheck.
- Done: full-dev condition table assembled; all baselines have n=489 except
  index methods.
- Running: S11b on R>=4; S12 whole-rule; dev-v2 V-Steer-given.
- Chained next: dev-v2 InstABoost, then remaining third-tier diagnostics/F2/
  F2b/C5/Q8/F1/F3/F4.
- Later queue: second-tier all-dev baselines, S11b, S12 whole-rule, v2 key
  comparisons; then third-tier diagnostics/F2/F2b/C5/Q8/F1/F3/F4.
- GPU1: 3 HF workers; disk remains at 10%.
- Disk `/data`: 10% used, approximately 2.8 TiB free.
- API: forbidden for P3; no calls made.
- Watchdog: hourly heartbeat active.

