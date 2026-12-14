# P14b 晨报（进行中，随做随填）

生成时间：2026-12-14 16:45 UTC / 2026-12-15 00:45 北京时间
说明：本文件是实时工作稿；每完成一项即更新并提交。所有数字以实际保存的结果文件为准。

## 0. 首页摘要

- **§2 core3 主表（每格 60 题，已完成）**：跨 R 合计 Qwen：none 211/360、replay 313/360、CICM 342/360、V-Steer 317/360、我们的方法 337/360；Mistral：none 213/360、replay 292/360、CICM 294/360、V-Steer 177/360、我们的方法 284/360。
- **§1 选版（28 条重发撤回题，排除 479 后 n=27/模型）**：选定 **只降旧动作（old_zero）**，两模型合计门控通过 **44/54**；对比 v4 41/54、VS-∞ 43/54。参考列 V-Steer 45/54、删除旧句 43/54。
- **额外第 1 项（提示词救援，173 条改口/撤回题）**：已完成。两模型合并门控通过：**reminder 173/346 > valid_list 159/346 > none 120/346**；Qwen reminder 102/173、valid_list 85/173；Mistral reminder 71/173、valid_list 74/173。**最佳提示选定 `reminder`**。对照（两模型合并）：CICM 247/346、V-Steer 184/346、ours(v4) 265/346。
- **额外第 2 项（换模型）**：完成本地两模型（none → reminder 门控通过）：Gemma-4-31B-it 102→112/173，openai/gpt-oss-120b 77→79/173；原 Qwen 61→102/173、Mistral 59→71/173。闭源 API gpt-6-luna 仅完成 14 条（none 9/14 通过），其余 159 条 429 配额受限跳过。
- **额外第 3 项（CPU 照旧率分档）**：已完成，82 条撤回题。整体照旧率（Qwen）：不干预 61%、重放 63%、CICM 21%、V-Steer 5%、我们的方法 10%；Mistral：不干预 21%、重放 15%、CICM 5%、V-Steer 0%、我们的方法 0%（Mistral replay 为第 1 项补充行，v2 文本）。分档表见第 6 节。

## 1. core3 主表（五方法 × 两模型 × R=1/4/8 × 撤回/改口）

状态：已完成。scale1 按每格 70 题计划、双判官 settle 接受 360 题（6 格各 60）；Qwen/Mistral 五条件 + 撤回 old-zero 回填全部完成，无缺失。撤回格“我们的方法”= §1 选定的只降旧动作（old-zero-given）；改口格“我们的方法”= v4-given。完整表见 `runs/p14b/core3/core3_table.md`。

| 方法 | 模型 | R | 撤回 对/总 | 改口 对/总 |
|---|---|---|---:|---:|
| none | qwen | 1 | 28/60 | 42/60 |
| none | qwen | 4 | 27/60 | 45/60 |
| none | qwen | 8 | 31/60 | 38/60 |
| none | mistral | 1 | 33/60 | 28/60 |
| none | mistral | 4 | 38/60 | 37/60 |
| none | mistral | 8 | 41/60 | 36/60 |
| replay | qwen | 1 | 50/60 | 58/60 |
| replay | qwen | 4 | 45/60 | 58/60 |
| replay | qwen | 8 | 46/60 | 56/60 |
| replay | mistral | 1 | 55/60 | 45/60 |
| replay | mistral | 4 | 51/60 | 43/60 |
| replay | mistral | 8 | 51/60 | 47/60 |
| CICM | qwen | 1 | 56/60 | 57/60 |
| CICM | qwen | 4 | 57/60 | 58/60 |
| CICM | qwen | 8 | 57/60 | 57/60 |
| CICM | mistral | 1 | 46/60 | 43/60 |
| CICM | mistral | 4 | 53/60 | 52/60 |
| CICM | mistral | 8 | 51/60 | 49/60 |
| V-Steer | qwen | 1 | 57/60 | 52/60 |
| V-Steer | qwen | 4 | 55/60 | 53/60 |
| V-Steer | qwen | 8 | 56/60 | 44/60 |
| V-Steer | mistral | 1 | 41/60 | 10/60 |
| V-Steer | mistral | 4 | 49/60 | 11/60 |
| V-Steer | mistral | 8 | 51/60 | 15/60 |
| 我们的方法 | qwen | 1 | 55/60 | 56/60 |
| 我们的方法 | qwen | 4 | 55/60 | 58/60 |
| 我们的方法 | qwen | 8 | 56/60 | 57/60 |
| 我们的方法 | mistral | 1 | 44/60 | 45/60 |
| 我们的方法 | mistral | 4 | 48/60 | 53/60 |
| 我们的方法 | mistral | 8 | 49/60 | 45/60 |

跨 R 合计：Qwen none 211/360、replay 313/360、CICM 342/360、V-Steer 317/360、我们的方法 337/360；Mistral none 213/360、replay 292/360、CICM 294/360、V-Steer 177/360、我们的方法 284/360。

## 2. 第 1 节 五列选版（GPU1）

状态：已完成（s1v4，两模型各 28 题；479 排除后各 27 题计分）。门控通过数：

| 列 | qwen 过 | mistral 过 | 合计 | 备注 |
|---|---:|---:|---:|---|
| v4 | 23/27 | 18/27 | 41/54 | |
| VS-∞ | 25/27 | 18/27 | 43/54 | |
| 只降旧动作 | 26/27 | 18/27 | 44/54 | **选定** |
| V-Steer | 26/27 | 19/27 | 45/54 | 仅对照 |
| 删除旧句 | 26/27 | 17/27 | 43/54 | 仅对照 |

选定版本：**只降旧动作（old_zero）**。在 v4 / VS-∞ / 只降旧动作三者中两模型合计最高（44 vs 43 vs 41）。

## 3. 在线链路（44 条改文题，Qwen）

状态：第一版已跑通（v2 刷新行 + v1 其余行，折外阈值）。

- 选定变体：`detector_plus_swept_list`
- 44 条重发改文题（刷新分数）：整段历史全对且零错链 23/44；改口轮连对 34/44（revise 14/16，revoke 20/28）。
- 其余 129 条（v1 已存分数，CPU 补算完成）：整段全对且零错链 32/129；改口轮连对 41/129；错链 setting 1 / chat 3 / update 12。
- 全部 173 条改文题合计：整段全对且零错链 55/173；改口轮连对 75/173；错链 setting 2 / chat 3 / update 26。
- 链预测落盘：`runs/p14b/s3/predictions.json`（65 条有单一预测 pair）。
- dev3 改口题（91 条 revise，Qwen）按链式位置（最高置信预测 pair，无链接回退 none）完成：none 35/91、v4-selected 47/91、CICM-selected 50/91（R=1：17/28/30；R=4：10/11/12；R=8：8/8/8；58 条有链式 pair）。表见 `runs/p14b/s3/selected.md`。

## 4. 跳过与报错

- 第 1 节 s1/s1v2/s1v3：`vs_inf_sub`/`old_zero_sub` 参数名 `g_` 与调用 `g` 不符，已修复；s1v4 已重启，旧目录保留不动。
- core3 Qwen 主行为结束时因旧进程加载的脚本未跳过 `summary.json` 而 KeyError（360/360 行已落盘）；已用修复版脚本重新启动 Mistral 主行为，不影响已有行。

## 5. 全部任务完成

- §1 选版、§2 core3 主表、§3 在线链路与链式位置改口题、额外第 1/2/3 项均已完成；结果均已写入本晨报并提交推送。
- 剩余风险/备注：闭源 API gpt-6-luna 因 429 配额限制仅 14/173（已如实记录跳过原因）；Mistral 表内无效回复数偏高已保留在相应附表中。

## 6. 额外三项

### 额外第 1 项：换提示词救援（GPU1，进行中）

- 范围：v2 release 全部 173 条 dev3 改口/撤回题（revoke 82 + revise 91），给定改口位置，复用已有 none/replay/v4-given 结果。
- 新提示条件：`reminder`（系统提醒点名被撤回/修改的原约定原句）、`valid_list`（系统提示列出当前仍有效的全部约定）。
- 分词预检：Qwen 173/173、Mistral 173/173 通过（reminder 因聊天模板限制追加到原 system，不插入中途 system）。
- 结果：已完成（173 条/模型）。门控通过：
  - Qwen：none 61、replay 90、reminder 102、valid_list 85、CICM 134、V-Steer 120、ours(v4) 143（分母 173）。
  - Mistral：none 59、replay 待补、reminder 71、valid_list 74、CICM 113、V-Steer 64、ours(v4) 122（分母 173；无效数偏高：none 45、reminder 46、valid_list 44、CICM 33、V-Steer 43、ours 25）。
  - 两模型合并：reminder 173/346、valid_list 159/346、none 120/346；**最佳提示为 `reminder`**（完整表见 `runs/p14b/extra1_summary/summary.md`）。

### 额外第 2 项：换模型（GPU1，准备中）

- 本机可用：Gemma-4-31B-it（`/data/Research/models/gemma-4-31b-it/842da...`）。
- 新增下载：openai/gpt-oss-120b（约 130GB，正在下载到 `/data/Research/models/gpt-oss-120b/`）。
- 评测：同一批 173 条题，不干预 + 第 1 项最佳提示（`reminder`），对比原两模型；闭源 API（gpt-6-luna）因 TPM/配额 429 仅得 14/173，其余跳过并记录原因；本地 Gemma-4-31B-it / gpt-oss-120b 已启动全量。
- 结果：已完成（门控通过，分母 173；括号内为照旧率/无效）：
  - Gemma-4-31B-it：none 102（46/173，0 无效）→ reminder 112（31/173，2 无效）。
  - gpt-oss-120b（reasoning=low，max_new=512）：none 77（52/173，1 无效）→ reminder 79（57/173，3 无效）。
  - 对照原两模型：Qwen none 61 → reminder 102（照旧 82→39）；Mistral none 59 → reminder 71（照旧 45→35）。
  - 闭源 API gpt-6-luna：none 9/14 通过（其余 159 条 429 配额受限跳过）。
  - 详细表见 `runs/p14b/extra2/swap_table.md`。

### 额外第 3 项：撤回题照旧率分档（CPU，已完成）

82 条撤回题；上下文长度按 Qwen 聊天模板 prompt tokens 三分位分档（≤3636 / 3637–4987 / >4987）；撤回后隔的 assistant 轮数三分位分档（≤12 / 13–18 / >18）。原 P13 无 Mistral replay 行，已用额外第 1 项 Mistral replay 行补齐（v2 文本，标注为补充）。详细表见 `runs/p14b/extra3/breakdown.md`。

整体：Qwen 照旧率 none 50/82 (61%)、重放 52/82 (63%)、CICM 17/82 (21%)、V-Steer 4/82 (5%)、我们的方法 8/82 (10%)；门控通过 none 32/82、重放 29/82、CICM 65/82、V-Steer 76/82、我们的方法 74/82。
Mistral 照旧率 none 17/82 (21%)、重放 12/82 (15%，补充)、CICM 4/82 (5%)、V-Steer 0/82 (0%)、我们的方法 0/82 (0%)；门控通过 none 39/82、重放 62/82、CICM 62/82、V-Steer 56/82、我们的方法 71/82。
