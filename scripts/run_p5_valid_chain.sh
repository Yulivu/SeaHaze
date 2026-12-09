#!/usr/bin/env bash
set -euo pipefail

ledger_metrics=/data/yuli/runs/p5/b/ledger_no_think/behavior_metrics.json
while [[ ! -f "$ledger_metrics" ]]; do
  sleep 30
done

root=/data/yuli/code/ACL_SeaHaze
cd "$root"
bash scripts/run_p5_raw_base_rate.sh
bash scripts/run_p5_b_valid_hf.sh
