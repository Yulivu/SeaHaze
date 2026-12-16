# Task 4：P14b 发布包全新空目录 GPU demo 验证（2026-12-16）

## 结论

- **能否一次跑通**：能，一次跑通（`RC=0`，无重试、无报错）。
- **总耗时**：外部实测墙钟 `125 s`；runner 内部 `total_seconds=122.13 s`，
  其中模型加载 `load_seconds=14.67 s`，20 题 × 2 条件生成与评分
  `107.46 s`。
- **汇总数字与主表一致性**：完全一致。`comparison_to_main_table.all_match=true`；
  两条件的 n/present/pass/valid/invalid/raw 汇总及 20 题逐题
  `gated/raw/valid/old_match/new_match` 标志全部一致（每条件 20/20）。

## 验证方式

- 使用最终归档 `ACL_SeaHaze_P14b_repro_20261216.tar.gz`
  （92,039,862 bytes，14,170 files，SHA-256
  `d06ce919bb0e23574b7c53971010e7326dd7289930d005b17361036c0a7deb52`）。
- 在远程新建空临时目录解压归档，只从包内 `source/ACL_SeaHaze.bundle`
  克隆源码并检出包内记录的 commit `12d3bf5`；只从包内 `demo/` 读取演示题
  与主表期望值。运行环境（`.venv-gpu`，Python 3.10.12 / torch 2.13.0+cu130 /
  transformers 5.17.0）与 Qwen 3.8-27B 本地快照（revision
  `37561816e66b5b9153b1b64c10968c18c1e6f4a0`）是包外运行前提，如
  `REPRODUCTION.md` 所述。
- 运行设备：单张 B300 GPU（GPU 0）；运行前有 ≥15% 显存余量检查。
- 命令：

```bash
python -m scripts.dev3v2.p14b_release_demo \
  --items demo/items_private.json \
  --model "$QWEN_MODEL" \
  --family qwen \
  --conditions none,v4-given \
  --max-new 64 \
  --gpu 0 \
  --out <private-demo-output-dir> \
  --expected demo/expected_main_table.json
```

- 协议：模型自带聊天模板、贪心解码、关闭思考
  （`enable_thinking=False`、`preserve_thinking=False`）、最多 64 token；
  输出 `chat_template_thinking=false`、`max_new_tokens=64`、
  `decoding=greedy`，两条件 `truncated=0`。

## 汇总数字

| 条件 | n | present | pass (gated) | raw | valid | invalid | truncated |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 20 | 20 | 10 | 10 | 20 | 0 | 0 |
| v4-given | 20 | 20 | 19 | 19 | 20 | 0 | 0 |

逐格 pass/2（10 个 `reset_type × operation` 格各 2 题）：

| 格 | none | v4-given |
|---|---:|---:|
| T1 revoke | 0/2 | 2/2 |
| T1 revise | 1/2 | 2/2 |
| T2 revoke | 2/2 | 2/2 |
| T2 revise | 0/2 | 1/2 |
| T3 revoke | 0/2 | 2/2 |
| T3 revise | 2/2 | 2/2 |
| T4 revoke | 2/2 | 2/2 |
| T6 revoke | 1/2 | 2/2 |
| T8 revoke | 0/2 | 2/2 |
| T8 revise | 2/2 | 2/2 |

与主表对应数字一致：主表保存的同一批 20 题 Qwen `none` 为 10/20
（raw 10、valid 20），`v4-given` 为 19/20（raw 19、valid 20）。演示集按
核心集主表每格 2 题确定性抽取，选题时要求主表两条件回复均不超过 48 token，
因此官方 64-token 重跑与历史 256-token 主表行逐题一致。

## 附加 CPU 报告复现校验（同一全新解压目录）

在同一个全新解压包内按 `REPRODUCTION.md` 命令重跑三个聚合报告，均成功且与
包内保存结果逐字节/逐 JSON 值一致：

| 报告命令 | 耗时 | 结果 |
|---|---:|---|
| `p14b_core3_summary --run runs/p14b/core3/scale1 --out <out>` | 0.09 s | `core3_report.json` 与 `core3_table.md` 均与包内保存完全一致 |
| `p14b_task2_report --root . --variant v1-maxnorm --cicm-spread-root runs/p14b/task2_spread/cicm_spread_v1-maxnorm --out <out>` | 1.49 s | `report.json` 与 `REPORT.md` 均完全一致，`all_targets_pass=true` |
| `p14b_expand_report --out runs/p14b/expand` | 3.10 s | 重算 `report.json` 与 `REPORT.md` 与包内原文件完全一致 |

## 说明与边界

- 该验证仅覆盖一个开源模型（Qwen）、条件 `none` 与 `v4-given`，与 P7 §6
  要求一致；不包含其他模型或注意力条件。
- 包内历史 Task 2/3/core3 行记录自身 `max_new_tokens=256`（贪心、思考关闭）；
  官方 64-token 协议用于本演示验证，并在 demo 选题上保证与主表一致。
- Task 3 新题注意力 4 条件在打包验证时仍按档位运行；未包含不完整的条件行，
  完成后另行生成最终 7 条件聚合报告。
