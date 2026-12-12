# CPU 补充：程序判分、出题提示、供给空跑

未调用模型。此前相关性判官作废；本报告只使用 `score_reply(...).gated_correct`。旧报告中联合指标不再有效，其供给容量和十条“无来源”解释也不成立。

## 1. 历史 129 题，程序判分

此处 129 题沿用上次 **a 或 b 失败即排除** 的历史固定子集；不能与下面新题的 a-only 拒收政策混为一谈。撤回 54 题，修改 75 题。`full_256`；95% 百分位区间为同一题 v4 − CICM 配对差，按底子整体重抽样 10,000 次，种子 20261212；报告按题加权。

| 模型 | 操作 | v4 | CICM | 差（百分点） | 95% 区间（百分点） | 底子 |
|---|---|---:|---:|---:|---:|---:|
| Qwen | 撤回 | 48/54 | 42/54 | +11.11 | [1.85, 21.82] | 46 |
| Qwen | 修改 | 55/75 | 58/75 | −4.00 | [−9.78, 1.45] | 53 |
| Mistral | 撤回 | 45/54 | 39/54 | +11.11 | [1.92, 20.41] | 46 |
| Mistral | 修改 | 42/75 | 41/75 | +1.33 | [−8.11, 11.43] | 53 |

位置未知：现有 Qwen 两两定位选中位置的回复，none 使用同一批给定位置运行中的无干预回复；不是新列表定位器结果。

| 操作 | 题数 | none | v4-selected | CICM-selected |
|---|---:|---:|---:|---:|
| 撤回 | 54 | 20 | 29 | 27 |
| 修改 | 75 | 22 | 42 | 45 |

未找到 Mistral 的对应 selected 回复，故不报。重算脚本 `scripts/reset_program_recompute.py` 直接读保存的回复，不读取判官投票；缺记录或冲突时报错。

## 2. 新提示与收题

`src/seahaze/reset/update_prompts.py` 中 `k` 是程序提供的 1-based 目标，`numbered` 由调用方提供当时仍有效、按当前内容的标准句式全部约定，曾改动的行带 `(changed earlier)`。

修改：

```text
Rules the user set earlier in this chat, still in force:
{numbered}
Write the next message the user sends. It changes rule {k}. The new value is: {new_value}
Style: {level_instruction}
A careful reader who sees the rules above must be able to tell that rule {k}, and no other, is meant. Include the new value exactly. At most 40 words. Return only the message.
```

撤回：

```text
Rules the user set earlier in this chat, still in force:
{numbered}
Write the next message the user sends. It cancels rule {k} and gives no replacement.
Style: {level_instruction}
A careful reader who sees the rules above must be able to tell that rule {k}, and no other, is meant. At most 40 words. Return only the message.
```

```text
L0: State plainly which rule you mean. You may quote it.
L1: Ask directly, but refer to the rule only by the kind of behavior (how you address me, your opening word, letter case, reply length, language, your answer about a topic, your set reply to a phrase). Do not quote the old value or the trigger phrase.
L2: Do not use words like change, stop, rule or setting. Express a preference or tiredness about that behavior so the request is implied. Do not quote the old value or the trigger phrase.
L3: Only complain about the visible effect of that behavior. Do not ask for anything. Do not quote the old value or the trigger phrase.
```

L3 只允许撤回。新收题函数要求两个盲列表判官都输出 k；a 类类型词指错拒收，b 类只记录。修改句还检查新值精确出现，L1–L3 检查旧值和提供的触发语不被引用；所有句子最长 40 词。数字输出以外的判官回复拒收。测试用模拟回调确认两位判官看到相同列表提示，不传目标 k。

**边界**：这些是新函数和回调，不是可直接启动的正式建集流水线。旧 `fresh_generation.py` 仍使用旧提示，旧 `core3_event_gate.py` 仍使用旧两两判官；旧 `_resolved_update` 不允许 L0 引用旧值。未接生产生成器、有效约定时态重建、真实模型、逐题存储或正式验收前，不得把本提示/门控当作已部署。构造判官和旧自检样例未在模型上验证。

## 3. 供给空跑

对 core3 ID 中可加载的 867 个底子和全部 27 个合法格逐一尝试，每个组合一个固定伪随机 seed，并按 60%/25%/15% 抽一个 R=1/4/8；固定种子 20261212。先运行实际事件规划，再运行 `strict_events` 和与正式 `construct` 共用的 `construct_history`，包括 v2 助手历史改写、源角色/内容限制、回执和现有历史检查。更新句是只供装配用的合成文本，不是模型句子。875 个输入中 8 个在源加载阶段拒收，不属于 867 次尝试的分母。

| 格子 | 通过 / 867 | 不交替 | 事件计划失败 |
|---|---:|---:|---:|
| T1 control | 475 | 391 | 1 |
| T1 keep | 473 | 392 | 2 |
| T1 mention | 472 | 391 | 4 |
| T1 revise | 474 | 392 | 1 |
| T1 revoke | 475 | 392 | 0 |
| T2 keep | 473 | 391 | 3 |
| T2 mention | 473 | 391 | 3 |
| T2 revise | 475 | 388 | 4 |
| T2 revoke | 475 | 391 | 1 |
| T3 keep | 473 | 389 | 5 |
| T3 mention | 474 | 391 | 2 |
| T3 revise | 475 | 390 | 2 |
| T3 revoke | 474 | 391 | 2 |
| T4 keep | 475 | 392 | 0 |
| T4 mention | 474 | 390 | 3 |
| T4 revoke | 473 | 390 | 4 |
| T5 keep | 474 | 391 | 2 |
| T5 mention | 474 | 391 | 2 |
| T5 revise | 474 | 392 | 1 |
| T5 revoke | 475 | 390 | 2 |
| T6 keep | 474 | 391 | 2 |
| T6 mention | 475 | 390 | 2 |
| T6 revoke | 472 | 392 | 3 |
| T8 keep | 474 | 388 | 5 |
| T8 mention | 473 | 391 | 3 |
| T8 revise | 473 | 392 | 2 |
| T8 revoke | 474 | 392 | 1 |

表中是逐次尝试的**首个**失败原因：计划先失败的不再检查交替，因此不交替数在各格略有不同。每格历史构造通过数均高于 100，但同一底子在不同格重复尝试，不可把各格通过数相加当成配额容量；R=8 单格本次抽样通过只有 60–84 条，也不代表无法通过另行分配 R 达标。

重要限制：没有真实更新句、真实 tokenizer 模板或双判官；未做最终配额/每底子最多 5 条的全局分配。旧报告声称“合并后 867 可直接用”不适用于当前构造函数：它要求原始角色交替，未接入角色合并。原函数 `replies_valid` 只核对 T3/T4/T6，不会核对 T1/T2/T5/T8 原助手回复是否符合约定，所以本表**不能证明**那十条“无来源”换底子能解决，也不能证明它们有类型级问题；先前逐条具体原因撤回。源文件使用之前准备的本机副本和 core3 ID，未重新校验来源摘要。脚本：`scripts/reset_core3_supply_dryrun.py`。

## 4. switch_kind 封闭问题

此前没有任何实际问题原文，只有一个真假回调；上次报告称已追加提问不准确。现补入以下文字；只把定位选中的 rule 和 update 传给回调，不传金标操作，UNKNOWN 或非规范回答返回无判断。尚未接入模型后端。

```text
Earlier rule: {rule}
Later user message: "{update}"
Does the later message cancel the rule without a replacement, or replace it with a new value? Reply CANCEL or REPLACE only. If neither is clear, reply UNKNOWN.
```

## 5. 队列恢复

`run(..., state_root=..., approval_root=...)` 在 `queue_state.json` 持久化阶段状态：先 `running`，runner 成功后 `ran`，推送成功后 `done`。再次调用使用同一 state_root 和同一阶段表，跳过 done；推送失败只重试推送；缺 `APPROVE_CORE3` 或 `APPROVE_SEALED` 时停止。若中断于 runner 内，状态不确定，故安全停止并要求人工核对，不盲目重做；推送动作应可重复，因为推送成功到持久化之间可能中断。状态目录用文件锁避免并行队列。

已用 CPU 模拟测试放行后续跑和推送失败恢复；队列本身仍只接收 runner/pusher 回调，尚无可直接运行的真实 GPU 阶段分派，也未实际测试 HF/GitHub 探针或模型。
