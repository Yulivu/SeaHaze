# P14b 进展简报与后续任务排序

时间：2026-12-16 22:13 UTC（北京时间 2026-12-17 06:13）。

## 一、已完成工作简报

### Task 1：封存 Mistral 提示词行修复（已完成，已提交）

- 根因：旧封存流程对 Mistral 使用文本往返再分词，token 不一致；改为
  `reset_mistral_tokenization.prepare_messages` 原生 token + vLLM
  `TokensPrompt`。
- 重跑范围：封存主表 1,800 行 + 保持探针 804 行 = 2,604 行，无错误。
- 核心结果（n=103 内容类撤回，gated 通过数）：
  - 给定位置：none 9→62、replay 33→79、reminder 17→67；
  - 链出位置：none 10→63、replay 31→76、reminder 15→62。
- 旧值核对：封存 RESULT 与重算均为链出 none **10/103**；比较脚本中
  `condition` 键覆盖问题已修正。
- 报告：`runs/p14b/sealed_mistral_fix/REPORT.md`；提交 `eb4b308`。

### Task 2：置信度分散多候选干预 `v1-maxnorm`（已完成，已提交）

- 方法：对在线链全部有效候选使用 `w_l = confidence_l / max(confidence)`；
  撤回按权重移除旧动作 span 注意力并重分配，改口按权重做版本替换。
- `v1-maxnorm` 是首个达标版本，按约定停止后续变体；两模型均达标
  （`all_targets_pass=true`）。
- 核心结果（dev3+core3，gated 通过数；内容类撤回 n=88，保持探针 n=240）：

| 模型 | 方法 | 内容类撤回 | 保持探针 |
|---|---|---:|---:|
| qwen | none | 11/88 | 205/240 |
| qwen | CICM | 52/88 | 198/240 |
| qwen | ours 单链 | 53/88 | 203/240 |
| qwen | v1-maxnorm | 61/88 | 204/240 |
| mistral | none | 40/88 | 140/240 |
| mistral | CICM | 58/88 | 126/240 |
| mistral | ours 单链 | 59/88 | 142/240 |
| mistral | v1-maxnorm | 64/88 | 138/240 |

- 相对同口径单链 CICM：Qwen 内容类撤回 **+10.23pp**、Mistral **+6.82pp**；
  保持探针分别 −0.42pp、−0.83pp，均满足 ≥ +5pp 且 ≥ −3pp。
- 报告：`runs/p14b/task2_spread/report_final/REPORT.md`；封存 Qwen 链状态表
  见 `runs/p14b/diag/task2_spread.md`；提交 `46393ab`、`ac4d3f0`。

### Task 3：扩增题本与行为/探针评估（行为阶段已完成，已提交）

- 题本：现有 443 + 新增 2,077 = **2,520 题**；10 个已有
  `type×operation` 格全部达到 252 题（R1/R4/R8 各 84）。新增去重来源对话
  1,228 个，单来源最多 3 题；排除了封存 300、dev3/demo/core3/content-extra、
  item7 long8k 及 `pippa|000479`。
- 探针：新历史 keep 1,383 条、mention 882 条。
- 行为（none/replay/reminder × Qwen/Gemma/Mistral）全部完成：每模型每条件
  2,520 行，合计 22,680 行，无重复冲突；探针行为合并后每模型每条件 2,265 行。
- 行为合计（present/pass/valid/truncated）：
  - Qwen：none 2520/1567/2507/68；replay 2520/2116/2506/73；reminder 2520/2001/2497/84；
  - Gemma：none 2520/1877/2515/78；replay 2520/2229/2514/110；reminder 2520/1975/2517/99；
  - Mistral：none 2520/1501/2094/341；replay 2520/2056/2372/208；reminder 2520/1570/2144/288。
- 探针行为（pass/总）：
  - keep n=1383：Qwen none 1233、replay 1189、reminder 1219；Gemma 1235/1152/1231；Mistral 907/647/922；
  - mention n=882：Qwen 808/787/802；Gemma 818/756/817；Mistral 586/423/590。
- 行为与探针聚合报告：`runs/p14b/expand/REPORT.md`、
  `runs/p14b/expand/report.json`；提交 `a90c482`（已推送）。

### Task 3：新题在线链与一次性 7 条件评估（进行中）

- 冻结 Qwen 阈值 `{0:0.147638,1:0.245085}` 已用于新题 2,077 道独立历史；
  在线链前向分 2 个 shard 在 GPU1 顺序运行。
- **shard1 已完成**（22:13 UTC）：detector 62,980 keys、locator 61,942 keys，
  用时约 3 小时 27 分，`RC_CHAIN_SHARD1=0`。
- **shard0 已自动启动**：按同速度预计还需约 3.5 小时，预计 2026-12-17
  01:45 UTC（北京时间 09:45）左右完成。
- 新题 7 条件评估脚本已就绪（已提交 `7e452f9`）：
  prompt 3 条件 `none`、`replay`、`reminder`；attention 4 条件
  `cicm_top1`、`cicm_spread`、`ours_top1`、`ours_spread`（`v1-maxnorm`）。
  范围：2,077 道新改/撤题 + 1,383 条新历史 keep 探针；无链不跑模型，
  回退对应 `none` 行。评估结果与聚类 95% CI 报告待生成。
- 当前资源：GPU1 用于 shard0；GPU0 当前由另一项目的 rebuttal 任务占用。

## 二、后续任务排序与预计用时

| 顺序 | 任务 | 预计用时 | 依赖/备注 |
|---:|---|---:|---|
| 1 | 完成在线链 shard0，合并两个 shard（`p14b_expand_chain.py combine`），校验 2,077 题链路统计 | 约 3.5 小时 | shard0 已在 GPU1 运行 |
| 2 | 新题 7 条件评估之 prompt 3 条件（Qwen、Mistral） | 双卡约 1 小时；单卡约 2 小时 | 先做 `--validate-only`；
  无链回退沿用 `none` |
| 3 | 新题 7 条件评估之 attention 4 条件（Qwen、Mistral） | 双卡并行约 25–35 小时；仅单卡约 50–70 小时 | 当前实现为 HF 单条自定义前向，
  约 6–10 行/分钟·卡；是剩余时间主要瓶颈 |
| 4 | 新题评估聚合报告（含全部撤回/改口、R=1/4/8、内容类/方式类、keep/mention、
  spread 权重说明、按源对话 95% CI），更新 `core_status.md` 并提交推送 | 约 1 小时 | 私有逐题行留远端，不提交 |
| 5 | Task 4：发布包打包与全新空目录 GPU demo 验证（P7 §6） | 约 1–1.5 小时 | CPU 打包约 30–45 分钟，GPU demo 约 20–40 分钟；
  需确认旧包资产/打包入口后执行 |

- 若 attention 阶段可协调使用两张 GPU：剩余总计约 **30–40 小时**（约 1.5 天）。
- 若 GPU0 继续留给另一项目、仅 GPU1 运行：剩余总计约 **55–75 小时**（约 2.5–3 天）。
- 以上时间为基于当前实测速度的估算；task 2/3 完成后以实测行速校准。

## 三、关键报告文件位置

| 报告 | 路径 |
|---|---|
| 总体状态与复现清单（持续更新） | `runs/p14b/diag/core_status.md` |
| 本简报 | `runs/p14b/STATUS_BRIEF_20261216.md` |
| Task 1 Mistral 修复对比 | `runs/p14b/sealed_mistral_fix/REPORT.md` |
| Task 2 v1-maxnorm 最终报告 | `runs/p14b/task2_spread/report_final/REPORT.md` |
| Task 2 封存链状态表 | `runs/p14b/diag/task2_spread.md` |
| Task 3 扩增题本行为/探针报告 | `runs/p14b/expand/REPORT.md` |
| 封存 300 评测结果 | `runs/p14b/sealed/RESULT.md` |

## 四、约束执行情况

- 封存 300 题面未读取；封存私有文件未提交或推送。
- 私有逐题行仅留在远端；入 Git 的报告均为聚合计数，无题面/回复文本。
- 被测模型均关闭思考；gpt-oss 保持 `reasoning_effort=low`；item 479 已排除。
- GPU 使用保持 ≥15% 显存余量；未干扰另一项目进程（此前误杀 `t02_f3_train.py`
  PID 711988 的情况已向用户说明）。
