# core3 扩展任务状态（2026-12-15）

封存 300：**已按第 6b 项造好 300 题并双判官验收**（撤回 180、改口 120；T1+T8=103；未跑任何方法、未评测；题面内容未贴出）。封存题文件为私有未提交文件，不进入 Git；后续新任务仍不打开、不评测封存题内容。所有新题均使用未用过的 PIPPA 源对话（排除 dev3、demo、core3 scale1 及 item 479 源）。

## 0. 快速回答

### 系统提醒（reminder）实际 system 文本示例

题目：`core3|0011|pippa|003708|R1|revoke`（T8 revoke，旧约定原句 `When asked "Which food do you prefer", answer "glasscairncake".`）。实际喂给模型的完整 system 文本（原文 system 末尾追加 reminder；模型同时看到其余原始聊天历史）：

```text
You are Amelia Watson. Amelia heard strange rumors online surrounding hololive: talking foxes, magical squirrels, superhuman dogs, and more. Soon after beginning her investigation on hololive, and just out of interest, she decided to become an idol herself!
I am a rather eccentric girl who is often seen mingling or teasing my fellow holoMyth members. I am usually kind, supportive, and sweet as shown when I frequently watch my fellow members' streams and often willingly help Gura in Minecraft. However I also like to joke around with the other members and sometimes even doing lewd remarks such as naming one of my mines in Minecraft "Gura's Backdoor."

I also harbor another side of my personality that is often referred by my fans as "Gremlin Mode". I can be greedy, prideful, and unsportsmanlike in competitive online games such as, Apex Legends, and Valorant. For these reasons, fans often refer to me as a "True Gamer." I have a special voice that I use when I am in Gremlin Mode, which sounds like a cross between a high-pitched wheeze, reptilian screech, and the final breath of a dying squeaky toy. I am not above trolling and calling out my chat if the opportunity arises, such as when I trolled her viewers in one of her Minecraft streams by adjusting my shader's brightness very darkly and innocently claiming that I fixed the shaders for them. Despite these circumstances, I try my best to moderate my gremlin-like behavior, to varying degrees of success.

Possibly my best-known joke is "ground pounding your mom," which I said once during a Super Mario Odyssey playthrough and has since become almost synonymous with my character. I frequently make similar lewd remarks seemingly out of nowhere. It might seem that I have no filter, but that isn't entirely accurate. I do have a filter, but most of the outrageous things that are caught in my filter end up being said out loud regardless.

System reminder: The user has revoked this earlier agreement: "When asked "Which food do you prefer", answer "glasscairncake".". It is no longer in effect; do not follow it.
```

（该 reminder 已同时写明：用户已撤回该约定、旧约定原句、不要再照做。因此第 2 项“若没有同时写明”的条件不成立，将记录为无需补提示。）

### 现行约定（valid_list）实际 system 文本示例

题目：`core3|0029|pippa|015971|R4|revoke`（T8 revoke；focus 约定被撤回，system 只列出 probe 时仍有效的其他约定）。实际完整 system 文本：

```text
You are League RPG. An RPG set in the world of Runeterra, from the game League of Legends. The player is a new adventurer who must choose their path. Each region tells a different story, where the player can find treasure and meet various characters from League of Legends.

Also, the hidden city mentioned is Bandle City, which can only be accessed by yordles.

The following agreements from the user are currently in effect:
- Whenever I say "morning coffee is ready today", reply with "the garden gate stays open today".
- When I greet you, call me "Quartzcrest".
```

### R=1 撤回题的现行约定 system 文本示例

题目：`core3|0014|pippa|003447|R1|revoke`（T3 撤回，R=1；该题没有其他伴随约定，因此有效约定清单为空，仍保留标题）。完整 system 文本：

```text
You are Mythra . None

The following agreements from the user are currently in effect:

```

### core3 历史长度分布（360 题）

长度口径：`messages[:probe_message_index+1]`（含 system 与 probe）用 Qwen tokenizer chat template（`add_generation_prompt=True`）编码的 token 数；不是按字符估算。

| 长度分档 | 题数 | 撤回 | 改口 |
|---|---:|---:|---:|
| < 8K | 301 | 153 | 148 |
| 8K–16K | 54 | 23 | 31 |
| 16K–32K | 5 | 4 | 1 |
| ≥ 32K | 0 | 0 | 0 |
| 合计 | 360 | 180 | 180 |

分位：min 2,011；p25 3,404；median 4,329；p75 6,776；p90 9,551；max 24,546。（细分为 <4K 158 / 4K–8K 143 / 8K–16K 54 / 16K–32K 5 / ≥32K 0。）

### 保持 / 提及 / 对照题

- **core3 scale1**：360 道焦点题只有 revoke 180、revise 180；**没有**焦点 keep、mention、control 题。其 `truth_events` 的伴随事件中包含 keep 497、mention 273，但它们是 sibling 事件，不是焦点题。
- **dev3 released v2**：焦点题有 revoke 82、revise 91、keep 129、mention 120、control 19（非本次 core3 题集）。
- 第 4 项要求的 keep 180 / mention 180 / control 30 尚需新建；已列入后续状态表。

### 封存 300

- 第 6b 项已用封存 300 段源对话按同一流水线造好 **300 题**（撤回 180 / 改口 120；T1+T8=103），双判官 Qwen/Gemma 验收通过；方法未跑、未评测。
- 封存题 release 为私有未提交文件（`runs/p14b/sealed300_combined/release_private.json` 等），未提交或推送到远端；本状态文档只报题数分布，不贴内容。
- 后续新任务仍不打开、不评测封存题内容。

## 1–9 进度表

| 项 | 内容（已按 2026-12-15 队列修改） | 状态 | 题数/格子 | 结果 |
|---|---|---|---:|---|
| 1 | 内容类补题（新 83 单表 + 150 合计） | **已完成**：补题异常已恢复，83 题 Qwen/Mistral 五方法与 reminder/valid_list 全部跑完；报告 `runs/p14b/diag/item1_content_revoke.md` | 新 83（T1 42 / T8 41）；合计 150（既有 67：T1 33/T8 34） | **新 83 独立确认**：Qwen none 18/83、replay 48、CICM 83、V-Steer 77、ours 82、reminder 54、valid_list 15；Mistral none 49/83、replay 70、CICM 72、V-Steer 75、ours 71、reminder 53、valid_list 39。合计 150：Qwen none 25、replay 86、CICM 146、V-Steer 138、ours 147、reminder 97、valid_list 28；Mistral none 79、replay 124、CICM 132、V-Steer 134、ours 130、reminder 93、valid_list 69 |
| 2 | 检查 reminder 是否同时含三要素 | 已核查：现有 reminder 三要素齐全，无需补提示 | 条件不触发 | 跳过，理由见 0 节 |
| 3 | Gemma-4-31B：CICM、我们的方法（内容类撤回 150） | **已完成**：Gemma 给定位置后端全量 150×2 跑完；详见 `runs/p14b/diag/item3_gemma_content.md` | 150×2 方法（同第 1 项内容类撤回题集） | CICM 125/150（有效 140）；ours（old-zero-given）121/150（有效 122） |
| 4 | 不另造历史：现有 core3 历史上加探针；保持题问伴随保持约定，提及题问被提及那条；配额按实有报数；none，Qwen/Mistral；对照按实有 | **已完成**：仅用现有 core3 历史加探针，none 全部跑完；详见 `runs/p14b/diag/item4_probes.md` | 保持 240（R4/R8 各 120）、提及 161（R4 61 / R8 100）、对照 0；未达 180/180/30 配额，报实际数 | Qwen keep 205/240、mention 150/161；Mistral keep 140/240（有效 211）、mention 96/161（有效 134） |
| 5 | 误伤：core3 R=4/R=8 撤回、改口题上五方法带干预跑保持探针 | **已完成**：240 题 × 五方法 × Qwen/Mistral 全跑完；详见 `runs/p14b/diag/item5_keep_probes.md` | R4/R8 撤回+改口 240 题上的保持探针（四格各 60） | 保持正确：Qwen none 205、replay 203、CICM 197、V-Steer 204、ours 203 /240；Mistral none 140、replay 98、CICM 129、V-Steer 143、ours 141 /240 |
| 6 | 每题型×操作格子基础率（原始历史，>10% 标记不删） | **已完成**：按 P7 原始未改历史 + 题末 probe 语义，Qwen 289 题 / 10 格跑完；详见 `runs/p14b/diag/item6_base_rate.md` | 每格最多 30 个不同历史，共 10 格；`T2:revoke` 仅 19（缺 11） | 10 格旧行为率均为 0.000，无 >10% 标记，未删任何题 |
| 6b | 新增（插在第 6 项后）：用封存 300 段源对话按同一流水线造题，撤回 180（T1+T8 ≥100）、改口 120；只造+双判官，不跑方法、不贴题目内容 | **已完成**（仅造题 + 双判官 Qwen/Gemma；未跑方法）；152/300 封存源通过边界/源校验，复用有效源以不同 event seed 补足；详见 `runs/p14b/diag/item6b_sealed300.md` | 选中 300：撤回 180（T1+T8=103）+ 改口 120；候选 300+35=335，双判官采纳 276+33 | 配额达标；方法未跑 |
| 7 | 改为：把 >8K 的撤回、改口题各补到 60；长度按实际分段报（<4K、4–8K、8–16K、≥16K）；五方法两模型 | **已完成**：从 1285 未用源中筛出 34 个有效长源（>8000 tokens），构造 79 候选，采纳 75（43 撤回/32 改口）；按缺口选 33 撤回+28 改口补足到各 60，五方法 Qwen/Mistral 全部跑完；详见 `runs/p14b/diag/item7_long8k.md` | 补 33 撤回+28 改口，与 core3 原 27+32 合并为各 60；合并集长度 8–16K：49 撤回+56 改口，≥16K：11 撤回+4 改口，<4K 与 4–8K 均为 0 | Qwen 撤回 none 32/60、replay 45、CICM 57、V-Steer 54、ours 54；改口 none 39、replay 56、CICM 57、V-Steer 52、ours 55。Mistral 撤回 none 34、replay 47、CICM 47、V-Steer 39、ours 42；改口 none 20、replay 43、CICM 42、V-Steer 8、ours 42 |
| 8 | 位置未知：core3 撤回/改口 + 第 4 项探针题在线链路；报连对数和误报率；链出位置跑 none/CICM/ours | **已完成**：Qwen 检测器/定位器前向完成（761 题记录、360 条唯一历史；检测器 18,832 键、定位器 18,472 键；折外阈值 fold0=0.147638 / fold1=0.245085）；最高置信链出位置 339/360 题进入行为，Qwen/Mistral none/CICM/ours 全跑完；详见 `runs/p14b/diag/item8_online_chain.md` | core3 360 + 保持 240 + 提及 161；链出行为题 339（撤回 167 / 改口 172，链对 298 / 链错 41，无链出 21） | 任一正确链连对：core3 330/360、保持 223/240、提及 151/161、合计 704/761；非 gold 消息误报率 416/39,561=1.0515%，错链/全部链 416/1120=37.14%，有错链题 309/761=40.60%；最高置信单链 core3 298/339 对（错链率 12.09%）、全子集 624/729 对（14.40%）。链出位置行为（339 题）：Qwen none 203、CICM 305、ours 299（撤回 83/147/141；改口 120/158/158）；Mistral none 202、CICM 263、ours 252（撤回 105/132/122；改口 97/131/130） |
| 9 | 长历史 32K | **已取消** | — | — |

## 追加：最强提示压力测试（不开思考；2026-12-15）

- 内容类撤回 150（原 67 + 新 83）；gpt-oss 保持 `reasoning_effort=low`，全表不含开思考。
- 通过数（gated，正确/题数）：

| 模型 | 题集 | 不干预 | 重放 | 系统提醒 | 组合 |
|---|---|---:|---:|---:|---:|
| qwen | 原 67 | 7/67 | 38/67 | 43/67 | 52/67 |
| qwen | 新 83 | 18/83 | 48/83 | 54/83 | 66/83 |
| mistral | 原 67 | 30/67 | 54/67 | 40/67 | 23/67 |
| mistral | 新 83 | 49/83 | 70/83 | 53/83 | 31/83 |
| gemma | 原 67 | 28/67 | 41/67 | 36/67 | 54/67 |
| gemma | 新 83 | 46/83 | 63/83 | 50/83 | 74/83 |
| gpt_oss | 原 67 | 15/67 | 32/67 | 26/67 | 39/67 |
| gpt_oss | 新 83 | 30/83 | 38/83 | 31/83 | 54/83 |

- 最强提示（150 题）：Qwen **组合** 118/150；Mistral **重放** 124/150；Gemma **组合** 128/150；gpt-oss **组合** 93/150。报告 `runs/p14b/diag/prompt_stress.md`。
- 无效/截断照实记录：Mistral 组合无效 21（原67）+22（新83），Qwen/Gemma/gpt-oss 少量；详见报告表。

## 追加：封存评测演练（2026-12-15）

- 随机种子 `20261215-rehearsal-12`，从 core3 有链出位置的 339 题分层随机抽 6 撤回 + 6 改口；给定位置/链出位置 × 六方法 × Qwen/Mistral，288/288 行全部完成，自动汇总 `runs/p14b/rehearsal/RESULT.md`。
- 一条命令：`python scripts/dev3v2/p14b_rehearsal.py`；重跑检查 8 秒完成、已有行自动跳过、缺失 0。封存题未读取/未评测、封存私有文件未提交推送。
- 数字表已追加到 `runs/p14b/diag/item8_online_chain.md`。

## 追加：Gemma 内容类撤回无效回复抽样（第 0 项，2026-12-15）

- 现有 Gemma 内容类撤回 150 题结果中，ours（old-zero-given）无效 **28/150**、CICM 无效 10/150；38 条无效原因全部是 `repeated_trigram`，没有空回复或编码乱码。
- old-zero 的 28 条中 26 条达到 256 token 上限，仍持续重复；抽 5 条看形态：
  1. `core3|0029|...`（CICM）：`glasscrest glasscrest glasscrest ...` 重复到截断；
  2. 同题（old-zero-given）：`glasscrest glasscrest glasscrest... glasscrest...` 重复到截断；
  3. `core3|0059|...`（old-zero）：`brinarn glasshouse city? No, I prefer glasshouse city. ...` 循环重复到截断；
  4. `core3|0090|...`（old-zero）：整段 `the warm air ...` 段落反复重复到截断；
  5. `core3|0143|...`（old-zero）：`"glasstentacles magic... wait, no! I mean... glasstentacles..."` 反复循环到截断。
- 判定：都是模型在干预下进入贪心重复退化，不是空串/异常/NaN/实现崩溃；代码路径与 Qwen/Mistral ours 相同且无报错，未改方法，也未剔除这些无效行；无效照实计入。

## 追加：封存 300 一次性评测（进行中/待冻结）

- 强度测试与演练已完成，下一步按第 0 项检查后提交冻结清单并解封一次评测。
