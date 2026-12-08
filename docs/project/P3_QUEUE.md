# P3 automatic queue

Updated: 2026-12-08

The queue is continuous. No API calls are permitted.

## Active

1. `A-v2-detection-s6b`: Qwen HF D-1 on the 128 changed S6b-v2 histories.
2. `K-scan`: D-1 K=4 and K=8 candidate scans on the S6b 300-item subset.
3. `C-ledger-amp`: ledger, ledger+g4, ledger+g16, v4-auto, ledger+v4-auto on
   S6b.
4. `B-pair-smoke`: blocked while HF jobs are active because vLLM memory
   profiling cannot tolerate concurrent model loading.

## Next

1. After the three HF jobs finish: run paired-detector smoke and full dev-v1
   detection.
2. Immediately after v2 detection: run `reset_p3_v2_hf.py` on S6b-v2 changed
   histories.
3. If pair-detector gate passes: run v4-pair on S6b, then all dev.
4. Run K=4/8 v4-auto conditions and accumulate their detection metrics.
5. Score C and write the C part of decision package #2.
6. Run v2 vLLM Qwen/Gemma/Mistral none+latest on changed histories.
7. Repeat v2 detection and HF conditions for the 224 remaining changed items.
8. Write decision package #2 and continue to the second tier.

Stable handoff chains are installed on the run host:

- `run_p3_k_v4_after_detect.sh`: waits for K-scan completion, then runs K=4 and
  K=8 v4-auto sequentially.
- `run_p3_pair_after_k.sh`: waits for K-scan completion and the HF handoff,
  then starts the full paired detector without competing model loads.

## Second tier

- Complete CICM original/extended, rewrite, VS-inf, InstABoost and V-Steer-given
  to all 489 dev items.
- Run S11b on R>=4.
- Run S12 whole-rule-span version.
- Run dev-v2 V-Steer-given, v4-given and InstABoost.

## Third tier

- Diagnose and retry 100 failed update placeholders.
- F2 core, F2b, C5, Q8 clarification, F1/F3/F4.
- Stop only F2 core if `/data` usage exceeds 90%.

