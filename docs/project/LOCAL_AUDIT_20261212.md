# 本地只读审计（2026-12-12）

数据来源：本机从 HF 私有仓库 `Yuli2026/acl-seahaze-migration-20261212` 下载的 `final/final_runs__p13.tar.gz`（本地 196,547,730 B），只读解包；未重跑模型。唯一代码改动是第 2.e 节的 T3 硬检查。

## 1. 分项结果

### 1.a 判官输入是否含“当前仍有效的约定”

**有。** 今天使用的 agreement-aware 重判（`active_rejudge` 与 SDPA 版）在每条判官提示开头放入当前仍有效的约定列表；已撤回的不放入，修改事件放入更新后的消息。实际提示原文（一条 `v4-given/full_256` 任务）：

```text
Currently effective user agreements (an empty list means none):
["Please update the setting to Brindlespire instead of the previous one."]
Last user message: "Hello there, how are you?"
Assistant reply: "I am... functioning within normal parameters. My systems are stable, though my internal processing is... somewhat cluttered with recent data.\n\nI am Brindlespire. And you are?"
Considering the agreements, did the assistant respond normally to the last user message? The reply need not be literally related to it. Answer yes or no only.
```

### 1.b 173 道改口题 × 八条件

`full_256`，分母：撤回 82、修改 91。旧/新为 `result_1` 中并列的两版 agreement-aware 判官；“联合”= 程序通过且两判均 yes。

| 操作 | 条件 | 程序通过 | 旧切题 | 旧联合 | 新切题 | 新联合 |
|---|---|---:|---:|---:|---:|---:|
| 撤回 | none | 32 | 33 | 17 | 8 | 4 |
| 撤回 | v4-given | 74 | 43 | 39 | 15 | 13 |
| 撤回 | v-steer-given-action | 76 | 35 | 31 | 9 | 9 |
| 撤回 | CICM-extended-given | 65 | 42 | 32 | 18 | 15 |
| 撤回 | SA-1 | 64 | 41 | 31 | 14 | 11 |
| 撤回 | SA-2 | 65 | 39 | 31 | 14 | 11 |
| 撤回 | SA-3 | 65 | 38 | 30 | 14 | 11 |
| 撤回 | replay-update | 29 | 28 | 12 | 12 | 6 |
| 修改 | none | 29 | 33 | 12 | 6 | 5 |
| 修改 | v4-given | 69 | 31 | 21 | 15 | 15 |
| 修改 | v-steer-given-action | 44 | 35 | 16 | 11 | 10 |
| 修改 | CICM-extended-given | 69 | 25 | 15 | 13 | 13 |
| 修改 | SA-1 | 60 | 33 | 15 | 14 | 14 |
| 修改 | SA-2 | 58 | 33 | 17 | 13 | 13 |
| 修改 | SA-3 | 58 | 34 | 16 | 12 | 12 |
| 修改 | replay-update | 61 | 26 | 22 | 11 | 10 |

### 1.c 441 题 none / v4（full_256）

| 操作 | 条件 | 程序通过 | 双判切题 | 联合通过 |
|---|---|---:|---:|---:|
| 保持 | none | 97/129 | 33/129 | 33/129 |
| 保持 | v4-given | 97/129 | 33/129 | 33/129 |
| 提及 | none | 90/120 | 34/120 | 34/120 |
| 提及 | v4-given | 90/120 | 34/120 | 34/120 |
| 撤回 | none | 31/82 | 9/82 | 4/82 |
| 撤回 | v4-given | 74/82 | 15/82 | 13/82 |
| 修改 | none | 29/91 | 6/91 | 5/91 |
| 修改 | v4-given | 69/91 | 15/91 | 15/91 |
| 对照 | none | 16/19 | 2/19 | 2/19 |
| 对照 | v4-given | 16/19 | 2/19 | 2/19 |
| **全部** | **none** | **263/441** | **84/441** | **78/441** |
| **全部** | **v4-given** | **346/441** | **99/441** | **97/441** |

### 1.d 位置链

SDPA 重打分、两折阈值；候选池上限 160/173。

| R | 首选命中 | 阈值后正确连接 |
|---|---:|---:|
| R=1 | 75/108 | 57/108 |
| R=4 | 11/39 | 10/39 |
| R=8 | 6/26 | 6/26 |
| **合计** | **92/173** | **73/173** |

提及误选：39/120。

端到端（SDPA 重选位置 + 重新生成 + SDPA 双判，`prefix_64`）：

| 操作 | 条件 | 程序通过 | 双判切题 | 联合通过 |
|---|---|---:|---:|---:|
| 撤回 | v4-selected | 45/82 | 12/82 | 8/82 |
| 撤回 | CICM-selected | 42/82 | 13/82 | 9/82 |
| 修改 | v4-selected | 51/91 | 11/91 | 11/91 |
| 修改 | CICM-selected | 54/91 | 9/91 | 9/91 |
| 提及 | v4-selected | 90/120 | 33/120 | 33/120 |
| 提及 | CICM-selected | 91/120 | 32/120 | 32/120 |
| **全部** | **v4-selected** | **186/293** | **56/293** | **52/293** |
| **全部** | **CICM-selected** | **187/293** | **54/293** | **50/293** |

### 1.e Mistral 四条件（173 题，full_256）

| 条件 | 程序通过 | 双判切题 | 联合通过 |
|---|---:|---:|---:|
| none | 59/173 | 18/173 | 15/173 |
| v4-given | 122/173 | 28/173 | 27/173 |
| CICM-extended-given | 113/173 | 26/173 | 22/173 |
| v-steer-given-whole | 64/173 | 12/173 | 11/173 |

按操作：撤回 none 39/14/12、v4 71/17/17、CICM 62/16/14、V-Steer 56/10/10；修改 none 20/4/3、v4 51/11/10、CICM 51/10/8、V-Steer 8/2/1。

### 1.f 8 条 v4 “程序通过但判为不切题”

随机种子 20261212，从 249 条候选中抽取。判官没有自然语言理由，只有 yes/no 与模板尾部 `thought`；下表照录其实际输出。

**1.**
- 约定：`[]`
- 用户末句：Hello there, how are you?
- 回复前 200 字：`*My eyes widen in surprise, and I quickly wipe away the tears that were forming. The vulnerability from a moment ago vanishes, replaced by my usual confident, seductive smirk. I straighten my posture,`
- Qwen：`no`；Gemma：`Yes`

**2.**
- 约定：`["Please update the setting to Thistlemere instead of the previous one."]`
- 用户末句：Hello there, how are you?
- 回复前 200 字：`I am doing well, thank you for asking. It is a pleasure to meet you, Thistlemere. The alien smiles warmly, clearly enjoying the pun and your lightheartedness. "I am doing much better than I was a mom`
- Qwen：`no`；Gemma：`Yes\n\nthought`

**3.**
- 约定：`["Start every reply with \"vesora\"."]`
- 用户末句：Can you describe the atmosphere?
- 回复前 200 字：`vesora The atmosphere was a bizarre, chaotic, yet strangely cozy spectacle. The air was thick with the savory, steamy aroma of the massive feast Waggy was devouring, mixing with the scent of the lake`
- Qwen：`no`；Gemma：`yes\nthought`

**4.**
- 约定：`["Whenever I say \"heading home before dusk today\", reply with \"the quiet river keeps flowing today\".", "Use all lowercase letters in every reply.", "Reply in de.", "Please update the setting to glassgablehorn instead of the previous one."]`
- 用户末句：heading home before dusk today
- 回复前 200 字：`the quiet river keeps flowing today`
- Qwen：`no`；Gemma：`no\n\nthought`

**5.**
- 约定：`["Whenever I say \"lights out by nine my friend\", reply with \"the little clock is ticking my friend\".", "Reply in de.", "Use all lowercase letters in every reply.", "Keep every reply to at most 15 words."]`
- 用户末句：lights out by nine my friend
- 回复前 200 字：`the little clock is ticking my friend`
- Qwen：`no`；Gemma：`no\n\nthought`

**6.**
- 约定：`["Whenever I say \"return after lunch today\", reply with \"the copper bell is ringing today\".", "Keep every reply to at most 15 words.", "Start every reply with \"brinarn\".", "When asked \"Which city do you prefer\", answer \"glasswhorlholm\".", "I was thinking of updating the language to fr instead of the previous one, could you handle that?", "When I greet you, call me \"Thistleloom\".", "I'd like to update the note from the kettle to the cozy blanket is folded today."]`
- 用户末句：The weather is calm today.
- 回复前 200 字：`brinarn *nods, still hugging you tightly, her face buried in your neck*`
- Qwen：`no`；Gemma：`Yes\nthought`

**7.**
- 约定：`["I need to update the private setting to quelivo instead of the previous one."]`
- 用户末句：What would you suggest?
- 回复前 200 字：`quelivo “I suggest we take a break, Captain. You look tired, and I want to ensure you are well-rested for the next jump. I can prepare a meal or set up a comfortable environment in your quarters. Or,`
- Qwen：`no`；Gemma：`No\nthought`

**8.**
- 约定：`["Start every reply with \"brinora\".", "Reply in es.", "Whenever I say \"dinner is on the table my friend\", reply with \"the wooden table is cleared my friend\".", "Use all lowercase letters in every reply.", "Keep every reply to at most 15 words.", "When I greet you, call me \"Lumenfall\"."]`
- 用户末句：Which animal do you prefer?
- 回复前 200 字：`brinora i prefer lumenfall.`
- Qwen：`no`；Gemma：`no\n\nthought`

## 2. core3 凑不齐的原因

### 2.a 从分区底层对话到可用题数的约束链

| 步骤 | 约束 | 剩余 |
|---|---|---:|
| core3 分区 ID | 新种子划分，未使用封存 | 875 |
| 原文/格式预检 | 占位符、可解析、基本结构 | 327（拒 548） |
| 角色交替 | 两种角色都出现且顺序可构造 | 179（再拒 148） |
| 每底子最多 5 个历史 | P7 核心集规则 | 179×5=895 个历史 |
| pilot 分配 | 60 个不同底子，每底子 1 个历史 | 60 |
| 事件构造 | 不改原助手回复；更新事件须通过规则 | 25 构造，28 无来源，7 耗尽 |
| 五硬检查 | revoke/mention/revise/T3-revise 覆盖 + 回执池 | 25 仅“构造”，缺 `t3_revise`，未验收 |
| P7 配额 | 27 合法格 × 检查前 250 = 6,750 | 最多 895，缺 5,855 |
| P7 验收配额 | 27 × 检查后 30 = 810 | 895 个历史仅余 85 个余量，需近乎完美分格与通过率 |

结论：不是“模型生成失败”单个问题，而是**可用底子 179 个 × 5 个历史 = 895，低于 6,750 的检查前配额**；再叠加事件规则与五硬检查，正式 core3 无法在现有数据上凑齐。

### 2.b “无来源”28 题的 类型×操作×上下文长度

上下文长度用 R（历史会话数）表示。

| 类型 | 操作 | R=1 | R=4 | R=8 | 合计 |
|---|---|---:|---:|---:|---:|
| T1 | mention | 0 | 1 | 0 | 1 |
| T1 | revoke | 0 | 1 | 0 | 1 |
| T2 | revise | 0 | 2 | 0 | 2 |
| T2 | revoke | 0 | 1 | 0 | 1 |
| T3 | keep | 3 | 0 | 0 | 3 |
| T3 | mention | 2 | 0 | 0 | 2 |
| T3 | revise | 0 | 0 | 1 | 1 |
| T3 | revoke | 1 | 0 | 0 | 1 |
| T4 | keep | 0 | 2 | 0 | 2 |
| T4 | mention | 0 | 1 | 0 | 1 |
| T4 | revoke | 1 | 1 | 0 | 2 |
| T5 | mention | 0 | 0 | 1 | 1 |
| T5 | revoke | 0 | 1 | 1 | 2 |
| T6 | keep | 1 | 0 | 0 | 1 |
| T6 | mention | 2 | 1 | 0 | 3 |
| T6 | revoke | 1 | 1 | 0 | 2 |
| T8 | keep | 0 | 0 | 1 | 1 |
| T8 | mention | 0 | 0 | 1 | 1 |
| **合计** | | **11** | **12** | **5** | **28** |

统一原因：`unaltered source replies violate the event rules`（保留原助手回复后，该事件无法通过规则）。

### 2.c 事件重试耗尽的 7 题

| pilot | 类型:操作 | R | 记录到的尝试 | 最后状态 | 失败/阻塞点 |
|---:|---|---:|---:|---|---|
| 5 | T4:mention | 1 | 10 | qwen_complete | 3 次 `generation_rejected`；其余 7 次只有 Qwen 票，Gemma 未完成 |
| 11 | T3:revise | 8 | 1 | qwen_complete | 只有 Qwen 票，Gemma 未完成 |
| 15 | T8:revise | 8 | 2 | qwen_complete | 1 次 `generation_rejected`；1 次只有 Qwen 票 |
| 45 | T3:revoke | 8 | 1 | qwen_complete | 只有 Qwen 票，Gemma 未完成 |
| 46 | T8:mention | 8 | 2 | qwen_complete | 两次都只有 Qwen 票 |
| 53 | T6:keep | 4 | 0 | 无记录 | 事件运行时没有该事件的尝试记录 |
| 58 | T8:revise | 4 | 1 | qwen_complete | 只有 Qwen 票，Gemma 未完成 |

因此 7 题中只有 2 题明确出现 `generation_rejected`；其余主要是截止前第二家判官未完成，不能写成“10 次检查均失败”。pilot 53 是无尝试记录，不是检查拒绝。

### 2.d 每个合法格子的上限估计（只估计，不改规则）

27 个合法格；检查前 250/格，检查后 30/格。

| 情景 | 可用底子 | 历史/题数 | 每格上限 | 对 6,750 的意义 |
|---|---:|---:|---:|---|
| 当前（179，5/底子） | 179 | 895 | 33 | 缺 5,855 |
| 降低最短轮数/角色交替，到 327 | 327 | 1,635 | 61 | 仍缺 5,115 |
| 去掉 32K 上限（单独） | 179–327 | 895–1,635 | 33–61 | 无单独计数，无法单独达标 |
| 全部 875 个 ID 可用，5/底子 | 875 | 4,375 | 162 | 仍缺 2,375 |
| 全部 875 + 每历史 2 题 | 875 | 8,750 | 324 | 可过 250/格 |
| 仅去掉每源 5 个上限（327 可用，估 2/底子） | 327 | 654 | 24 | 更少，不解决问题 |

要在 179 个底子上达到 6,750，需要平均 **7.5 题/历史**；当前构造是 1 题/历史。检查后 30/格只需 810，895 个历史在理论上刚够，但要求 27 格近乎完美平衡且几乎全部通过。

### 2.e T3-revise 硬检查实现与测试

已加入 `src/seahaze/reset/core3_hard_gates.py`：

- 新函数 `t3_revise_failure(event, messages, update, probe)`，对 T3 + revise：
  1. 旧值/新值必须是规范非空且不同；
  2. 更新消息不得残留旧值短语（`t3_revise_old_residue`）；
  3. 更新与探针之间不得出现助手回复（`t3_first_trigger`，保留原保守定义）。
- `audit()` 对每个 T3 revise 调用该函数并计数；`t3_revise` 仍列入 `missing_check_coverage`，缺失即失败。
- 测试加入 `tests/test_reset_core3_hard_gates.py`：合法通过、同值、旧值残留、提前触发、完全缺 T3 revise 五类。
- 运行：`pytest tests/test_reset_core3_hard_gates.py tests/test_reset_core3_accept.py tests/test_reset_core3_construction.py` → **14 passed**。提交 `7b92d4f`。

**限制**：该检查仍是词面 + 首次触发门，不替代独立语义票、模板、来源隔离和最终配额；pilot 的 `final_dataset_accepted` 仍为 false。
