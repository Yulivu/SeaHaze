# core3 扩展任务状态（2026-12-15）

封存 300：未打开、未评测、未生成题；目前仅有底子 ID 清单记录，相关运行目录中未发现已经造好的封存题文件；无 `APPROVE_SEALED`。内容类补题继续运行中，未打断。所有新题均使用未用过的 PIPPA 源对话（排除 dev3、demo、core3 scale1 及 item 479 源）。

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

- 目前仅有新划分的封存 300 底子 ID 清单记录；**没有已造好的封存题**可报告。
- 未打开、未读取、未评测封存内容；未找到 `APPROVE_SEALED`。后续仍不打开。

## 1–9 进度表

| 项 | 内容（已按 2026-12-15 队列修改） | 状态 | 题数/格子 | 结果 |
|---|---|---|---:|---|
| 1 | 内容类补题（新 83 单表 + 150 合计） | **已完成**：补题异常已恢复，83 题 Qwen/Mistral 五方法与 reminder/valid_list 全部跑完；报告 `runs/p14b/diag/item1_content_revoke.md` | 新 83（T1 42 / T8 41）；合计 150（既有 67：T1 33/T8 34） | Qwen 合计：none 25/150、replay 86、CICM 146、V-Steer 138、ours 147、reminder 97、valid_list 28；Mistral 合计：none 79、replay 124、CICM 132、V-Steer 134、ours 130、reminder 93、valid_list 69 |
| 2 | 检查 reminder 是否同时含三要素 | 已核查：现有 reminder 三要素齐全，无需补提示 | 条件不触发 | 跳过，理由见 0 节 |
| 3 | Gemma-4-31B：CICM、我们的方法（内容类撤回 150） | **已完成**：Gemma 给定位置后端全量 150×2 跑完；详见 `runs/p14b/diag/item3_gemma_content.md` | 150×2 方法（同第 1 项内容类撤回题集） | CICM 125/150（有效 140）；ours（old-zero-given）121/150（有效 122） |
| 4 | 不另造历史：现有 core3 历史上加探针；保持题问伴随保持约定，提及题问被提及那条；配额按实有报数；none，Qwen/Mistral；对照按实有 | **已完成**：仅用现有 core3 历史加探针，none 全部跑完；详见 `runs/p14b/diag/item4_probes.md` | 保持 240（R4/R8 各 120）、提及 161（R4 61 / R8 100）、对照 0；未达 180/180/30 配额，报实际数 | Qwen keep 205/240、mention 150/161；Mistral keep 140/240（有效 211）、mention 96/161（有效 134） |
| 5 | 误伤：core3 R=4/R=8 撤回、改口题上五方法带干预跑保持探针 | **已完成**：240 题 × 五方法 × Qwen/Mistral 全跑完；详见 `runs/p14b/diag/item5_keep_probes.md` | R4/R8 撤回+改口 240 题上的保持探针（四格各 60） | 保持正确：Qwen none 205、replay 203、CICM 197、V-Steer 204、ours 203 /240；Mistral none 140、replay 98、CICM 129、V-Steer 143、ours 141 /240 |
| 6 | 每题型×操作格子基础率（原始历史，>10% 标记不删） | **已完成**：按 P7 原始未改历史 + 题末 probe 语义，Qwen 289 题 / 10 格跑完；详见 `runs/p14b/diag/item6_base_rate.md` | 每格最多 30 个不同历史，共 10 格；`T2:revoke` 仅 19（缺 11） | 10 格旧行为率均为 0.000，无 >10% 标记，未删任何题 |
| 6b | 新增（插在第 6 项后）：用封存 300 段源对话按同一流水线造题，撤回 180（T1+T8 ≥100）、改口 120；只造+双判官，不跑方法、不贴题目内容 | **已完成**（仅造题 + 双判官 Qwen/Gemma；未跑方法）；152/300 封存源通过边界/源校验，复用有效源以不同 event seed 补足；详见 `runs/p14b/diag/item6b_sealed300.md` | 选中 300：撤回 180（T1+T8=103）+ 改口 120；候选 300+35=335，双判官采纳 276+33 | 配额达标；方法未跑 |
| 7 | 改为：把 >8K 的撤回、改口题各补到 60；长度按实际分段报（<4K、4–8K、8–16K、≥16K）；五方法两模型 | **已完成**：从 1285 未用源中筛出 34 个有效长源（>8000 tokens），构造 79 候选，采纳 75（43 撤回/32 改口）；按缺口选 33 撤回+28 改口补足到各 60，五方法 Qwen/Mistral 全部跑完；详见 `runs/p14b/diag/item7_long8k.md` | 补 33 撤回+28 改口，与 core3 原 27+32 合并为各 60；合并集长度 8–16K：49 撤回+56 改口，≥16K：11 撤回+4 改口，<4K 与 4–8K 均为 0 | Qwen 撤回 none 32/60、replay 45、CICM 57、V-Steer 54、ours 54；改口 none 39、replay 56、CICM 57、V-Steer 52、ours 55。Mistral 撤回 none 34、replay 47、CICM 47、V-Steer 39、ours 42；改口 none 20、replay 43、CICM 42、V-Steer 8、ours 42 |
| 8 | 位置未知：core3 撤回/改口 + 第 4 项探针题在线链路；报连对数和误报率；链出位置跑 none/CICM/ours | **已完成**：Qwen 检测器/定位器前向完成（761 题记录、360 条唯一历史；检测器 18,832 键、定位器 18,472 键；折外阈值 fold0=0.147638 / fold1=0.245085）；最高置信链出位置 339/360 题进入行为，Qwen/Mistral none/CICM/ours 全跑完；详见 `runs/p14b/diag/item8_online_chain.md` | core3 360 + 保持 240 + 提及 161；链出行为题 339（撤回 167 / 改口 172，链对 298 / 链错 41，无链出 21） | 任一正确链连对：core3 330/360、保持 223/240、提及 151/161、合计 704/761；非 gold 消息误报率 416/39,561=1.0515%，错链/全部链 416/1120=37.14%，有错链题 309/761=40.60%；最高置信单链 core3 298/339 对（错链率 12.09%）、全子集 624/729 对（14.40%）。链出位置行为（339 题）：Qwen none 203、CICM 305、ours 299（撤回 83/147/141；改口 120/158/158）；Mistral none 202、CICM 263、ours 252（撤回 105/132/122；改口 97/131/130） |
| 9 | 长历史 32K | **已取消** | — | — |
