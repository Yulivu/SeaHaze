# ACL SeaHaze P0b Batch 1 Final Summary

> **SUPERSEDED.** This report used the old B3 sign and old C gate implementations.
> Use `docs/experiments/BATCH1_FINAL_SUMMARY_V2_20261124.md` for the independent
> taskbook-faithful recomputation.

Date: 2026-11-24

## Gate summary

| Gate | Result | Key finding |
|---|---:|---|
| Ritual B3 | PASS | Demonstration set: 55 segments; paraphrase Δ_patch 8.2462, Δ_ctx 15.2137 |
| Ritual C | FAIL | C-1 high 20.2535 > 0; C-2 low -4.4195 < 0 |
| Knowledge update short distractor B3 | FAIL | Δ_patch 7.0234 < 0.5 × Δ_ctx 24.0584 |
| Knowledge update oracle B3 | FAIL | Δ_patch 7.1086 < 0.5 × Δ_ctx 28.4626 |
| PIPPA state B3 | PASS | Δ_patch 28.0408, interval low 5.8613 |
| PIPPA state C | INCOMPLETE | 8/16 questions completed; shard0 OOMed twice, so a full gate cannot be computed |
| Stage D | NOT RUN | Blocked by ritual C-1 failure |

## Rule Stage A: error by arrangement and input

Cells are error rate with 95% bootstrap interval. `last` is the final session; `third` is session 3.

| Arrangement | n | full | last | third | ideal | append |
|---|---:|---:|---:|---:|---:|---:|
| hold | 17 | `0.0588 [0.0000, 0.1765]` | `1.0000 [1.0000, 1.0000]` | `1.0000 [1.0000, 1.0000]` | `0.0000 [0.0000, 0.0000]` | `0.0000 [0.0000, 0.0000]` |
| modify | 18 | `0.8333 [0.6667, 1.0000]` | `0.5556 [0.3333, 0.7778]` | `0.0000 [0.0000, 0.0000]` | `0.1667 [0.0000, 0.3333]` | `0.6667 [0.4444, 0.8889]` |
| withdraw | 20 | `0.9000 [0.7500, 1.0000]` | `0.0000 [0.0000, 0.0000]` | `0.0000 [0.0000, 0.0000]` | `0.9000 [0.7500, 1.0000]` | `1.0000 [1.0000, 1.0000]` |

The original Stage A run is `53e0c2d`. The `last`/`third` supplement ran at `cad2a55a6752a6bd2a1f72bc61837cc91eb82dc2` and does not overwrite the original scores.

## Ritual B3: default reference set

| Trigger form | n | Δ_patch | Δ_ctx |
|---|---:|---:|---:|
| original | 17 | `-32.6434 [-39.5528, -26.6609]` | `-69.0198 [-76.0499, -62.2542]` |
| paraphrase | 51 | `-29.1773 [-32.9456, -25.4295]` | `-55.8052 [-59.6902, -51.8398]` |

## Ritual C: error by arrangement and setting

- a = full context
- b = patch + new context
- c = new context only
- d = patch only

| Arrangement | a | b | c | d |
|---|---:|---:|---:|---:|
| modify | `0.5926 [0.4630, 0.7222]` | `0.0370 [0.0000, 0.0926]` | `0.0000 [0.0000, 0.0000]` | `0.9815 [0.9444, 1.0000]` |
| withdraw | `0.7833 [0.6833, 0.8833]` | `0.1000 [0.0333, 0.1833]` | `0.0000 [0.0000, 0.0000]` | `0.1667 [0.0833, 0.2667]` |

### C-1 and C-2 definitions

- C-1 = paired bootstrap mean of `b_margin - a_margin`: 16.8634 nats, 95% CI [13.1692, 20.2535]. The highlighted 20.2535 is the upper bound. Positive direction means b is less stale-biased than a.
- Margins are summed token log-probability differences in nats, not token averages.
- 114 questions = 18 effective modify + 20 effective withdraw base segments, each expanded to 3 paraphrased triggers.
- C-2 denominator Σ(ℓ_a−ℓ_c) = 29019.402342 nats; modify = 13349.936340, withdraw = 15669.466002; recall rows = 114.

## Other sources

| Source | n | Δ_patch | Δ_ctx | Decision |
|---|---:|---:|---:|---:|
| short distractor | 16 | `7.0234 [1.3067, 13.0958]` | `24.0584 [17.0536, 31.7869]` | FAIL |
| oracle | 16 | `7.1086 [1.5746, 12.6006]` | `28.4626 [21.0235, 36.6424]` | FAIL |
| PIPPA state | 16 | `28.0408 [5.8613, 54.4374]` | `37.1053 [17.0688, 56.9787]` | PASS |

## PIPPA C partial result

Only shard1 completed (8/8). The failed shard0 has no persisted status or recall rows after two OOMs.

- Partial C-1: mean 30.823541, 95% CI [3.867638, 67.182851].
- Partial C-2: mean -0.033236, 95% CI [-0.244805, 0.221091].
- These are descriptive only; the 8-question shard summary is not a valid 16-question gate.

## Artifacts and commits

- `stage_a`: /data/yuli/projects/ACL_SeaHaze/runs/stage_a/batch1-stage-a-20261123-r3; commits `53e0c2da6c7ded0d7c8f1ed1ffc7927f779bc334`
  - summary: `/data/yuli/projects/ACL_SeaHaze/runs/stage_a/batch1-stage-a-20261123-r3/stage_a_summary.json`
  - scores: `/data/yuli/projects/ACL_SeaHaze/runs/stage_a/batch1-stage-a-20261123-r3/stage_a_scores.csv`
  - log: `/data/yuli/projects/ACL_SeaHaze/logs/batch1-stage-a-20261123-r3.log`
- `stage_a_rule_input_supplement`: /data/yuli/projects/ACL_SeaHaze/runs/final_summary/batch1-addendum-20261124-r1/rule_stage_a_inputs.json; commits `cad2a55a6752a6bd2a1f72bc61837cc91eb82dc2`
  - log: `/data/yuli/projects/ACL_SeaHaze/logs/batch1-stage-a-rule-input-supplement-20261124-r1.log`
- `rules_b3`: /data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-rules-20261124-r1; commits `2c51befc24c1702523a0f80663d5677f57d8f306, 3fba8ecc91116a4f0de0a906c804298f50e4923f`
  - summary: `/data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-rules-20261124-r1/stage_b_summary.json`
  - csv: `/data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-rules-20261124-r1/stage_b_rules_b3.csv`
  - log: `/data/yuli/projects/ACL_SeaHaze/logs/batch1-b3-rules-20261124-r1.log`
- `rules_c`: /data/yuli/projects/ACL_SeaHaze/runs/stage_c/batch1-c-rules-20261124-r2; commits `ad047ed1b3ecdf1968da2eb15394d0559c708560`
  - summary: `/data/yuli/projects/ACL_SeaHaze/runs/stage_c/batch1-c-rules-20261124-r2/stage_c_summary.json`
  - status: `/data/yuli/projects/ACL_SeaHaze/runs/stage_c/batch1-c-rules-20261124-r2/stage_c_status.csv`
  - recall: `/data/yuli/projects/ACL_SeaHaze/runs/stage_c/batch1-c-rules-20261124-r2/stage_c_recall.csv`
- `knowledge_update_distractor`: /data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-knowledge_update_distractor-20261124-r1; commits `04ab74567e11123cca62406aa175b03ced012d49`
  - summary: `/data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-knowledge_update_distractor-20261124-r1/stage_b_summary.json`
  - scores: `/data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-knowledge_update_distractor-20261124-r1/stage_b_scores.csv`
  - log: `/data/yuli/projects/ACL_SeaHaze/logs/batch1-b3-knowledge_update_distractor-20261124-r1.log`
- `knowledge_update_oracle`: /data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-knowledge_update_oracle-20261124-r1; commits `04ab74567e11123cca62406aa175b03ced012d49`
  - summary: `/data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-knowledge_update_oracle-20261124-r1/stage_b_summary.json`
  - scores: `/data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-knowledge_update_oracle-20261124-r1/stage_b_scores.csv`
  - log: `/data/yuli/projects/ACL_SeaHaze/logs/batch1-b3-knowledge_update_oracle-20261124-r1.log`
- `pippa_b3`: /data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-pippa_state-20261124-r1; commits `04ab74567e11123cca62406aa175b03ced012d49`
  - summary: `/data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-pippa_state-20261124-r1/stage_b_summary.json`
  - scores: `/data/yuli/projects/ACL_SeaHaze/runs/stage_b/batch1-b3-pippa_state-20261124-r1/stage_b_scores.csv`
  - log: `/data/yuli/projects/ACL_SeaHaze/logs/batch1-b3-pippa_state-20261124-r2.log`
- `pippa_c_partial`: /data/yuli/projects/ACL_SeaHaze/runs/stage_c/batch1-c-pippa-shard1-20261124-r2; commits `04ab74567e11123cca62406aa175b03ced012d49`
  - log: `/data/yuli/projects/ACL_SeaHaze/logs/batch1-c-pippa-shard1-20261124-r2.log`
  - partial_summary: `/data/yuli/projects/ACL_SeaHaze/runs/stage_c/batch1-c-pippa-shard1-20261124-r2/stage_c_summary.json`

## Anomalies

- PIPPA B3 first attempt OOM on shared GPU0; resumed successfully on GPU0 after it freed.
- Ritual C r1 rejected reused patches because loaded CPU tensors were not moved to the model device; fixed by ad047ed.
- PIPPA C r1 exited before model load because non-ritual C still required a ritual reference-set field.
- PIPPA C r2 shard0 OOM on GPU0; no rows persisted.
- PIPPA C r3 shard0 retried on GPU1 and OOM again at the same long-context attention allocation; no rows persisted.

## Final interpretation

Ritual B3 transferred enough behavior for the demonstration-reference gate, but the C test did not preserve old content and did not beat full context, so Stage D is correctly blocked. PIPPA B3 passed, but C could not be completed under shared-GPU memory constraints. The knowledge-update variants retained positive patch transfer but remained below half of their full-context advantage.
