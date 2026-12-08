# P3 status

Updated: 2026-12-08, checkpoint after A-S6b completion

- Done: vLLM and HF passed smoke; dev-v2 built and structurally checked.
- Done: 1,206 dev-v2 items; 352 changed histories, 854 unchanged.
- Done: dev-v2 S6b D-1 detection, 128 items / 12,946 candidate pairs.
- Done: dev-v2 S6b HF, 768 rows. `none` rose from v1 `0.3672` to v2
  `0.4609`; explicit `0.5312`; v4-given `0.6094`.
- Running: dev-v2 remaining-history detection, J1 scoring.
- Running: D-1 K=4 complete; K=8 auto-span generation in progress.
- Running: ledger amplification, 828/1,500 rows.
- Queued and automatically chained: K=4 then K=8 v4-auto; full paired
  detector after K handoff.
- Next after current jobs: score A/C/K results, then v2 vLLM three-model pass,
  remaining 224 v2 histories, and decision package #2.
- Later queue: second-tier all-dev baselines, S11b, S12 whole-rule, v2 key
  comparisons; then third-tier diagnostics/F2/F2b/C5/Q8/F1/F3/F4.
- GPU1: 91% utilization, 222,532/275,040 MiB; three HF workers active.
- Disk `/data`: 10% used, approximately 2.8 TiB free.
- API: forbidden for P3; no calls made.
- Watchdog: hourly heartbeat active.

