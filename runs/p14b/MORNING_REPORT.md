# P14b 晨报（进行中，随做随填）

生成时间：2026-12-14 16:45 UTC / 2026-12-15 00:45 北京时间
说明：本文件是实时工作稿；每完成一项即更新并提交。所有数字以实际保存的结果文件为准。

## 0. 首页摘要

- **§1 选版（28 条重发撤回题，排除 479 后 n=27/模型）**：选定 **只降旧动作（old_zero）**，两模型合计门控通过 **44/54**；对比 v4 41/54、VS-∞ 43/54。参考列 V-Steer 45/54、删除旧句 43/54。
- **额外第 1 项（提示词救援，173 条改口/撤回题）**：已完成。两模型合并门控通过：**reminder 173/346 > valid_list 159/346 > none 120/346**；Qwen reminder 102/173、valid_list 85/173；Mistral reminder 71/173、valid_list 74/173。**最佳提示选定 `reminder`**。对照（两模型合并）：CICM 247/346、V-Steer 184/346、ours(v4) 265/346。
- **额外第 2 项（换模型）**：完成本地两模型（none → reminder 门控通过）：Gemma-4-31B-it 102→112/173，openai/gpt-oss-120b 77→79/173；原 Qwen 61→102/173、Mistral 59→71/173。闭源 API gpt-6-luna 仅完成 14 条（none 9/14 通过），其余 159 条 429 配额受限跳过。
- **额外第 3 项（CPU 照旧率分档）**：已完成，82 条撤回题。整体照旧率（Qwen）：不干预 61%、重放 63%、CICM 21%、V-Steer 5%、我们的方法 10%；Mistral：不干预 21%、重放 15%、CICM 5%、V-Steer 0%、我们的方法 0%（Mistral replay 为第 1 项补充行，v2 文本）。分档表见第 6 节。

## 1. core3 主表（五方法 × 两模型 × R=1/4/8 × 撤回/改口）

状态：pilot 已通过；scale1 已按每格 70 计划、双判官 settle 接受 360 题（6 格各 60）。Qwen 主行为 360/360 已生成完毕；Qwen/Mistral 撤回 old-zero 回填均已完成。GPU1 空闲后已并入 core3：Mistral 主行为按奇偶分片在 GPU0/GPU1 并行（一卡一模型），19:43 时已完成 93/360 行，剩余自动续跑。

| 方法 | 模型 | R | 撤回 对/总 | 改口 对/总 | 备注 |
|---|---|---|---|---|---|
| none | qwen | 1 | - | - | - |
| none | qwen | 4 | - | - | - |
| none | qwen | 8 | - | - | - |
| none | mistral | 1 | - | - | - |
| none | mistral | 4 | - | - | - |
| none | mistral | 8 | - | - | - |
| replay | qwen | 1 | - | - | - |
| replay | qwen | 4 | - | - | - |
| replay | qwen | 8 | - | - | - |
| replay | mistral | 1 | - | - | - |
| replay | mistral | 4 | - | - | - |
| replay | mistral | 8 | - | - | - |
| CICM | qwen | 1 | - | - | - |
| CICM | qwen | 4 | - | - | - |
| CICM | qwen | 8 | - | - | - |
| CICM | mistral | 1 | - | - | - |
| CICM | mistral | 4 | - | - | - |
| CICM | mistral | 8 | - | - | - |
| V-Steer | qwen | 1 | - | - | - |
| V-Steer | qwen | 4 | - | - | - |
| V-Steer | qwen | 8 | - | - | - |
| V-Steer | mistral | 1 | - | - | - |
| V-Steer | mistral | 4 | - | - | - |
| V-Steer | mistral | 8 | - | - | - |
| v4（暂定；选版后替换） | qwen | 1 | - | - | - |
| v4（暂定；选版后替换） | qwen | 4 | - | - | - |
| v4（暂定；选版后替换） | qwen | 8 | - | - | - |
| v4（暂定；选版后替换） | mistral | 1 | - | - | - |
| v4（暂定；选版后替换） | mistral | 4 | - | - | - |
| v4（暂定；选版后替换） | mistral | 8 | - | - | - |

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

## 5. 下一步

- 打通 core3 pilot 6 题（构造→生成→双判官→五方法→评分）。
- core3 已放量：scale1 每格计划 70 题（共 420 题），Qwen 生成+判官已完成；Gemma 判官运行中；settle 后每格封顶 60 题。
- GPU1：额外第 1 项完成；正在跑额外第 2 项全量（Gemma → gpt-oss，none+reminder），随后 Mistral replay 与 §3 链式位置。
- GPU0：core3 Qwen 行为评测中，之后 Mistral；随后各自回填 old-zero-given 撤回格。
- 完成后回填 core3 主表与额外 2 结果到晨报并最终提交。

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
