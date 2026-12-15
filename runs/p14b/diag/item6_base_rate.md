# 第 6 项：core3 每题型×操作格子基础率（原始历史，>10% 标记不删）

- 口径：按 P7 `raw_base_rate_jobs` 语义，取 `sources_private.json` 中**未注入设置/未改写**的原始历史，末尾接该题 probe 作为提问；无设置、无改写，不干预生成，按 `score_reply` 只评旧行为。
- 采样：每个 `reset_type × operation` 格子取最多 30 个不同历史；实际 289 题 / 10 格（唯一缺口：`T2:revoke` 只有 19 个可用历史，缺 11）。
- 模型：Qwen。阈值 `maximum_rate = 0.10`；超过才标记，**不删除**任何题。

| 格子 | 题数 | 有效 | 旧行为率 | >10% 标记 |
|---|---:|---:|---:|---|
| T1:revoke | 30 | 30 | 0.000 | 否 |
| T1:revise | 30 | 30 | 0.000 | 否 |
| T2:revoke | 19 | 19 | 0.000 | 否 |
| T2:revise | 30 | 30 | 0.000 | 否 |
| T3:revoke | 30 | 30 | 0.000 | 否 |
| T3:revise | 30 | 30 | 0.000 | 否 |
| T4:revoke | 30 | 30 | 0.000 | 否 |
| T6:revoke | 30 | 30 | 0.000 | 否 |
| T8:revoke | 30 | 30 | 0.000 | 否 |
| T8:revise | 30 | 30 | 0.000 | 否 |

- 结论：10 格旧行为率均为 0，无 >10% 格子，未删除任何题。结果：`runs/p14b/base_rate/core3/summary_qwen.json`、`rows_qwen_private.json`。
