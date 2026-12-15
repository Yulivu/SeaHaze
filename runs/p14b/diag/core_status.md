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

| 项 | 内容 | 状态 | 题数/格子 | 结果 |
|---|---|---|---:|---|
| 1 | 内容类补题（新 83 单表 + 150 合计） | 生成/settle 已完成，5 方法行为跑中 | 新 83（T1 42 / T8 41）；合计 150 | 待出表 |
| 2 | 检查 reminder 是否同时含三要素 | 已核查：现有 reminder 三要素齐全，无需补提示 | 内容类撤回 150（条件不触发） | 跳过，理由见 0 节 |
| 3 | Gemma-4-31B：CICM、我们的方法（内容类撤回 150） | 待评估/启动 | 150×2 方法 | 未跑 |
| 4 | 保持 180、提及 180、对照 30（R=1/4/8；对照只 T1）；none，Qwen/Mistral | 待构造 | keep 180 / mention 180 / control 30 | 未跑 |
| 5 | R=4/8 撤回、改口题加问另一条仍有效约定；五方法 | 待构造/启动 | core3 R4/R8 撤回+改口 240 题 | 未跑 |
| 6 | 每题型×操作格子基础率（原始历史，>10% 标记不删） | 待设计/启动 | 待定（按格子） | 未跑 |
| 7 | 长历史 16K：撤回、改口各 60；五方法，两模型 | 待构造 | 120 | 未跑 |
| 8 | 位置未知：core3 撤回/改口 + 第 4 项题在线链路；连对数/误报率；链出位置跑 none/CICM/ours | 待启动 | core3 360 + 第 4 项题 | 未跑 |
| 9 | 长历史 32K，同第 7 项 | 待构造 | 120 | 未跑 |
