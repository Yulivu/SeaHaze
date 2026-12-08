# P3 status

Updated: 2026-12-08, first P3 checkpoint

- Done: vLLM and HF both passed smoke on GPU1; dev-v2 built and tested.
- Done: 1,206 dev-v2 items; 352 histories changed, 854 unchanged.
- Done: v1/v2 structural check passed for all 1,206 items; only assistant
  history changed.
- Running: dev-v2 S6b detection; D-1 K=4/8 scan; ledger amplification; paired
  detector smoke.
- Next: full paired detector, v2 HF conditions, v2 vLLM three-model pass,
  K-scan v4-auto, ledger-amplification scoring, decision package #2.
- Later queue: second-tier all-dev baselines, S11b, S12 whole-rule, v2 key
  comparisons; then update-failure diagnosis, F2/F2b, C5, Q8 audit and F1/F3/F4.
- GPU1: 93% utilization, 225,006/275,040 MiB; four P3 workers active.
- Disk `/data`: 10% used, approximately 2.8 TiB free.
- API: forbidden for P3; no calls made.
- Watchdog: hourly heartbeat active.

