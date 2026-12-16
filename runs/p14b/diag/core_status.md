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

## 复现清单（Task 3：每张表 → 结果文件 / 命令 / 提交哈希）

通用环境（远端 `/data/Research/projects/ACL_SeaHaze`）：`PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RESET_ALLOW_LOCAL_MODEL=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1`；Python 为 `.venv-gpu/bin/python`。私有逐题行只在远端，不提交；下列 Markdown/JSON 汇总均已提交。表内数字都可用对应 `*.json` 汇总文件复核。

| 报告 / 表 | 结果文件（提交内） | 复现命令（在项目根执行） | 代码/报告提交 |
|---|---|---|---|
| core3 主表 + 跨 R 合计（`runs/p14b/core3/core3_table.md`） | `runs/p14b/core3/core3_report.json`；原始行 `runs/p14b/core3/scale1/behavior/{qwen,mistral}/*.json` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_core3_summary --run runs/p14b/core3/scale1 --out runs/p14b/core3` | 报告 `2db6f2f`；汇总脚本 `b4a77f5` |
| §3 在线链路（`runs/p14b/s3/online_chain.md`） | `runs/p14b/s3/predictions.json`；原始分数行 `runs/dev3_replay_265db29/locate/qwen`、`runs/dev3v2_locate/qwen` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_online_chain --out runs/p14b/s3` | `8629e7d` |
| §3 链式位置改口表（`runs/p14b/s3/selected.md`） | `runs/p14b/s3/selected/summary.json`；原始行同目录 | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_s3_selected --release runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json --predictions runs/p14b/s3/predictions.json --out runs/p14b/s3/selected --gpu 1` | 表 `4879256`；脚本 `2bf3ab2` |
| 额外第 1 项提示救援（`runs/p14b/extra1_summary/summary.md`） | `runs/p14b/extra1_summary/report.json`；行 `runs/p14b/extra1/rows_{qwen,mistral}.json`、已有 `runs/dev3_inputs/p13-restored-095c9cb5b18d/runs/p13/` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_rescue_summary --release runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json --extract runs/dev3_inputs/p13-restored-095c9cb5b18d --rescue runs/p14b/extra1 --out runs/p14b/extra1_summary` | 报告 `2bf3ab2`；脚本 `b4a77f5` |
| 额外第 2 项换模型（`runs/p14b/extra2/swap_table.md`） | `runs/p14b/extra2/swap_table.json`；行/汇总 `runs/p14b/extra2/rows_*.json`、`summary_*.json` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_swap_table --extra1 runs/p14b/extra1_summary --extra2 runs/p14b/extra2 --out runs/p14b/extra2`；原始行由 `p14b_model_swap --release runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json --out runs/p14b/extra2 --backend {gemma,gpt_oss} --condition none,reminder` 生成（API 行为 `--backend api --condition none`，配额受限） | `7b8edde` |
| 额外第 3 项长度/轮数分档（`runs/p14b/extra3/breakdown.md`） | `runs/p14b/extra3/report.json`；原始行 `runs/dev3_inputs/p13-restored-095c9cb5b18d/runs/p13/` 与 `runs/p14b/extra1/rows_mistral.json` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_cpu_breakdown --release runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json --extract runs/dev3_inputs/p13-restored-095c9cb5b18d --rescue runs/p14b/extra1 --out runs/p14b/extra3` | 报告 `402623d`；脚本 `b8bae7b` |
| 第 1 项内容类补题 + 150 合计（`runs/p14b/diag/item1_content_revoke.md`） | `runs/p14b/diag/item1_content_revoke.json`；原始行 `runs/p14b/core3/scale1/behavior`、`runs/p14b/content_style/core3_content_extra/behavior`、`runs/p14b/content_style/core3_prompt_rescue`、`runs/p14b/content_style/core3_extra_prompt_rescue` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_item1_report`（默认路径即上述结果） | `2012118` |
| 第 3 项 Gemma 内容类撤回（`runs/p14b/diag/item3_gemma_content.md`） | `runs/p14b/content_style/gemma_content_methods/gemma/summary.json` 与同目录逐题 `*.json`（私有，不提交） | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_gemma_content --release runs/p14b/core3/scale1/release_private.json --release runs/p14b/content_style/core3_content_extra/release_private.json --out runs/p14b/content_style/gemma_content_methods --gpu 0`；Markdown 表由 `summary.json` 汇总 | `2012118` |
| 第 4 项保持/提及探针（`runs/p14b/diag/item4_probes.md`） | 原始行 `runs/p14b/probes/core3/behavior_none/{qwen,mistral}/*.json`（私有）；报告由脚本直接读行 | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_item4_report --root runs/p14b/probes/core3/behavior_none --out runs/p14b/diag/item4_probes.md` | `2012118` |
| 第 5 项 R4/R8 保持探针五方法（`runs/p14b/diag/item5_keep_probes.md`） | `runs/p14b/diag/item5_keep_probes.json`；原始行 `runs/p14b/probes/core3/behavior_five/{qwen,mistral}/*.json` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_item5_report --root runs/p14b/probes/core3/behavior_five --out runs/p14b/diag/item5_keep_probes.md --json-out runs/p14b/diag/item5_keep_probes.json` | `2012118` |
| 第 6 项每格基础率（`runs/p14b/diag/item6_base_rate.md`） | `runs/p14b/base_rate/core3/summary_qwen.json`、`plan.json`、`rows_qwen_private.json` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_item6_base_rate --release runs/p14b/core3/scale1/release_private.json --sources runs/p14b/core3/scale1/sources_private.json --out runs/p14b/base_rate/core3 --family qwen --gpu 0`；Markdown 表由 `summary_qwen.json` 汇总 | `2012118` |
| 第 6b 项封存 300 造题/双判官（`runs/p14b/diag/item6b_sealed300.md`） | `runs/p14b/sealed300_combined/summary.json`；各阶段 `runs/p14b/sealed300_{full,topup}/{plan_private,records_private,release_private,settle_private}.json`（私有，不提交） | 规划：`python -m scripts.dev3v2.p14b_sealed300_full_plan --out runs/p14b/sealed300_full`、`python -m scripts.dev3v2.p14b_sealed300_topup_plan --out runs/p14b/sealed300_topup`；生成/结算：`python -m scripts.dev3v2.p14b_core3 gen --run <run> --family {qwen,gemma} --gpu {0,1}`、`python -m scripts.dev3v2.p14b_core3 settle --run <run>`；合并摘要为 `sealed300_combined/summary.json` | `2012118` |
| 第 7 项 >8K 补量五方法（`runs/p14b/diag/item7_long8k.md`） | `runs/p14b/diag/item7_long8k.json`；长度 `runs/p14b/long8k/item7_lengths.json`；原始行 `runs/p14b/core3/scale1/behavior` + `runs/p14b/long8k/eval_supp/behavior` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_item7_report --core3 runs/p14b/core3/scale1/release_private.json --supp runs/p14b/long8k/eval_supp/release_private.json --lengths runs/p14b/long8k/item7_lengths.json --out runs/p14b/diag/item7_long8k.md --json-out runs/p14b/diag/item7_long8k.json`；长度表由 `p14b_item7_eval`（默认参数）生成 `item7_lengths.json` | 报告 `2382a4b`；相关脚本 `2012118`/`2382a4b` |
| 第 8 项位置未知在线链路 + 探针 + 端到端（`runs/p14b/diag/item8_online_chain.md`） | `runs/p14b/diag/item8_online_chain.json`；原始链 `runs/p14b/online_chain/core3/{report,details_private,chained_positions}.json`、行为 `runs/p14b/online_chain/core3/behavior`、`probe_behavior`、`runs/p14b/core3/scale1/behavior` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_item8_report --chain runs/p14b/online_chain/core3/report.json --details runs/p14b/online_chain/core3/details_private.json --chained runs/p14b/online_chain/core3/chained_positions.json --release runs/p14b/online_chain/core3/behavior_release_private.json --behavior runs/p14b/online_chain/core3/behavior --core3-behavior runs/p14b/core3/scale1/behavior --probe-none runs/p14b/probes/core3/behavior_none --probe-behavior runs/p14b/online_chain/core3/probe_behavior --core3-release runs/p14b/core3/scale1/release_private.json --out runs/p14b/diag/item8_online_chain.md --json-out runs/p14b/diag/item8_online_chain.json`；前向链由 `python -m scripts.dev3v2.p14b_item8_chain`（默认参数）生成，链出位置准备 `p14b_item8_prepare` | 报告/脚本 `9c350bb`；链/准备/行为脚本 `2382a4b` |
| 最强提示压力测试（`runs/p14b/diag/prompt_stress.md`，亦附录于 item8 报告） | `runs/p14b/diag/prompt_stress.json`；原始行 `runs/p14b/prompt_stress/{qwen,mistral,gemma,gpt_oss}/rows_*.json` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_prompt_stress_report --out runs/p14b/diag/prompt_stress.md --json-out runs/p14b/diag/prompt_stress.json`；生成行用 `python -m scripts.dev3v2.p14b_prompt_stress --backend <fam> --conditions <conds>`（不开思考，gpt-oss `reasoning_effort=low`） | `9c350bb` |
| 封存评测演练（`runs/p14b/rehearsal/RESULT.md`） | `runs/p14b/rehearsal/RESULT.md`；逐行 `runs/p14b/rehearsal/rows/`（私有，不提交） | `.venv-gpu/bin/python scripts/dev3v2/p14b_rehearsal.py`（一条命令启动、断点续跑并自动汇总） | `9c350bb` |
| 内容类 vs 方式类总表（`runs/p14b/diag/content_vs_style.md`） | `runs/p14b/diag/content_vs_style_report.json`；原始行见下 | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_content_vs_style_report --dev-release runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json --dev-extract runs/dev3_inputs/p13-restored-095c9cb5b18d --extra1 runs/p14b/extra1 --extra2 runs/p14b/extra2 --core-release runs/p14b/core3/scale1/release_private.json --core-run runs/p14b/core3/scale1 --core-prompt runs/p14b/content_style/core3_prompt_rescue --core-swap runs/p14b/core3_swap --core-content-swap runs/p14b/content_style/core3_content_swap --out runs/p14b/diag` | `4a65210` |
| dev3 vs core3 诊断（`runs/p14b/diag/dev3_vs_core3.md`） | `runs/p14b/diag/dev3_vs_core3_report.json`；原始行 `runs/dev3_inputs/p13-restored-095c9cb5b18d/runs/p13/`、`runs/p14b/extra1`、`runs/p14b/core3/scale1/behavior` | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_diag_dev3_vs_core3 --dev-release runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json --dev-extract runs/dev3_inputs/p13-restored-095c9cb5b18d --dev-rescue runs/p14b/extra1 --core-release runs/p14b/core3/scale1/release_private.json --core-behavior runs/p14b/core3/scale1/behavior --out runs/p14b/diag` | `788a071` |
| T3/T4/T6 历史改写审计（`runs/p14b/diag/history_rewrite.md`） | `runs/p14b/diag/history_rewrite_summary.json`；原始行同 dev3 vs core3 | `.venv-gpu/bin/python -m scripts.dev3v2.p14b_history_rewrite_audit --dev-release runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json --dev-extract runs/dev3_inputs/p13-restored-095c9cb5b18d --dev-rescue runs/p14b/extra1 --core-release runs/p14b/core3/scale1/release_private.json --core-behavior runs/p14b/core3/scale1/behavior --out runs/p14b/diag` | `b73c043` |
| 封存 300 一次性评测（`runs/p14b/sealed/RESULT.md`） | 汇总在 `runs/p14b/sealed/RESULT.md`；私有逐题行在 `runs/p14b/sealed/rows/`，不提交 | 冻结清单校验后：`.venv-gpu/bin/python -u scripts/dev3v2/p14b_sealed_eval.py --stage all`（只允许基础设施失败时带 `--retry-reason` 重跑，不改配置/方法） | 冻结代码 `9c350bb`；冻结清单 `745607e` |

- 说明：`runs/p14b/MORNING_REPORT.md` 是以上各表的晨报摘录，不单独生成；其余手动排版的 Markdown 表（item3/item6/item6b 和 core_status 中的快速表）均由相邻 JSON 汇总直接誊写，未引入额外计算。
- 封存评测相关私有文件（`sealed300_*/release_private.json`、`sealed/keep_probes_r48_private.json`、`sealed/online_chain/*`、`sealed/rows/*`、封存逐题日志）均不进入 Git，也不在报告中输出题面或生成原文。

## 追加：封存 300 一次性评测（已完成，2026-12-15）

- 冻结清单 `runs/p14b/sealed/FREEZE.json`（提交 `745607e`，SHA256 `f4a4a7a5297d11c02a1551c1abeefb39de2a30223a67bcddd8134e22778e36c0`）；冻结代码提交 `9c350bbae83150aa32d206f9a42ff0275626da65`。冻结后未改脚本/方法/阈值，未发生重试（远端无 `retries.log`），一次性运行。
- 2026-12-15 07:59 UTC 启动，11:12 UTC 聚合完成（约 3 小时 12 分）。封存 300 题来自 149 个不同源对话；固定 Qwen 检测器 + 折外阈值 `{0:0.147638,1:0.245085}` 的在线链完成，278 题有链出位置、22 题无链出按不干预计。
- 完整结果在 `runs/p14b/sealed/RESULT.md`（SHA256 `b00532011139f3814e12b48cbfc9e542091672e33afaae5b7f9af2f164b56272`，26,982 字节），已拉回本地并提交；私有逐题行 `runs/p14b/sealed/rows/`、`result.json`、`online_chain/`、探针私有文件只在远端，不进入 Git、未推送。
- 行数核对：prompt Qwen 3,204 / Mistral 2,604 / Gemma 2,400 / gpt-oss 2,400；attention Qwen 3,006 / Mistral 3,006 / Gemma 412；合计 17,032 行，与 `sealed_aggregate` 日志一致。R4/R8 保持探针 201 题×五方法已包含在报告中。
- 主要内容类撤回通过数（`n=103`，两套位置见报告主表）：
  - 给定位置：Qwen none 27、replay 56、reminder 63、CICM 102、V-Steer 93、ours 102、最强提示(combined) 82；Mistral none 9、replay 33、reminder 17、CICM 88、V-Steer 86、ours 87、最强提示(replay) 33；Gemma none 52、replay 76、reminder 59、最强提示(combined) 90、CICM 90、ours 92（CICM/ours 仅 103 条内容类撤回）；gpt-oss none 26、replay 47、reminder 36、最强提示(combined) 64。
  - 在线链出位置：Qwen none 27、replay 52、reminder 56、CICM 79、V-Steer 72、ours 76、最强提示(combined) 64；Mistral none 10、replay 31、reminder 15、CICM 76、V-Steer 76、ours 76、最强提示(replay) 31；Gemma none 51、replay 69、reminder 55、最强提示(combined) 78、CICM 73、ours 74；gpt-oss none 24、replay 40、reminder 35、最强提示(combined) 55。
- 无效/截断照实计入（如 Mistral 给定位置 none 有效 133/300、截断 177；报告逐格列出有效/无效/截断）。报告包含按 R=1/4/8 拆分、保持探针按源操作拆分、最强提示表，以及按 `base_id` 源对话聚类重抽样 2,000 次的 95% CI。
- 运行结束后已移除 `runs/p14b/pause_idle`，空闲保护进程 PID `473466` 继续运行；两张 GPU 当前空闲（利用率 0%，显存已释放）。

## 追加：封存 Mistral 提示行修复（Task 1，2026-12-15）

- 根因：封存旧脚本通过 vLLM `VLLMTextProvider`（`chat_template_kwargs=None`）先 `apply_chat_template(tokenize=False)` 再重分词，Mistral 模板往返产生 token 不一致；改为 `reset_mistral_tokenization.prepare_messages` 的原生 token ids + `vllm.TokensPrompt`。未改旧封存脚本/旧行文件/阈值/采样；新脚本独立写入 `runs/p14b/sealed_mistral_fix/shard{0,1}/`（私有行不提交）。
- 重跑范围：主表 1800 行 + 保持探针 804 行 = 2604 行，两个 shard 各 1302 行，无错误。聚合对比报告 `runs/p14b/sealed_mistral_fix/REPORT.md`（不含回复或题面文本）。
- 核心旧→新（given/chained，gated 通过数，n=103 内容类撤回）：given none 9→62、replay 33→79、reminder 17→67；chained none **10→63**（核对旧值应为 10，非 17）、replay 31→76、reminder 15→62。保持探针 n=71：given none 14→45、replay 22→30；chained none 20→45、replay 22→33。有效回复显著上升（例如 given none 有效 133→257/300、截断 177→37/300）。行级回复完全一致 258/2604，通过判定一致 1503/2604。
- Mistral 旧值 17 vs 封存 RESULT 10 核对：封存 `runs/p14b/sealed/RESULT.md` 与重算均为 **10/103**（正确）。根因是 `p14b_sealed_mistral_compare.py::load_old_rows` 用 `row["condition"]` 做键，链出 no-link fallback 的 attention 行（`ours`/`CICM`/`V-Steer`）的 `condition` 也是 `none`，覆盖了同题的 prompt `none` 行；改为用 `row["method"]`（缺失才回退 `condition`）后重生成 `REPORT.md`/`comparison.json`，链出 none 恢复 10/103（+53，10+53=63）。封存脚本、旧行、阈值与清单均未改动。

## 追加：Task 2 置信度分散多候选干预（dev3+core3，2026-12-15）

- 方法 `v1-maxnorm`：对在线链路每个候选 `(old, update)` 用 `w_l = confidence_l / max(confidence)`；撤回按权重移除所有候选 old span 的注意力并重分配到非 old/非 new token；改口按权重做版本替换。无链出不干预（与 item8 端到端一致），阈值/采样不变；只用候选位置，gold 位置仅用于事后统计。
- 范围：dev3 改口/撤回 173（有链 85）+ core3 改口/撤回 360（有链 339）+ core3 保持探针 240（有链 232）；计划 656 行。Mistral dev3 基线原先缺 13 条无链 `none` 行，已用 `p14b_item8_behavior` 补齐（`runs/p14b/task2_spread/baseline_dev3_missing/`，私有不提交）。
- 结果（gated 通过数；Qwen 与 Mistral 均全部达标；第一个通过版本即停止后续变体）：

| 模型 | 方法 | 内容类撤回 全/有链 | 全部撤回 | 全部改口 | 改口+撤回 | 保持探针 全/有链 |
|---|---|---:|---:|---:|---:|---:|
| qwen | none | 11/88 / 9/66 | 126/262 | 161/271 | 287/533 | 205/240 / 197/232 |
| qwen | CICM | 52/88 / 50/66 | 190/262 | 213/271 | 403/533 | 198/240 / 190/232 |
| qwen | ours | 53/88 / 51/66 | 184/262 | 211/271 | 395/533 | 203/240 / 195/232 |
| qwen | v1-maxnorm | 61/88 / 59/66 | 194/262 | 211/271 | 405/533 | 204/240 / 196/232 |
| mistral | none | 40/88 / 31/66 | 160/262 | 123/271 (有效 223) | 283/533 (有效 428) | 140/240 / 134/232 |
| mistral | CICM | 58/88 / 49/66 | 191/262 | 172/271 (有效 226) | 363/533 (有效 437) | 126/240 / 120/232 |
| mistral | ours | 59/88 / 50/66 | 178/262 | 165/271 (有效 222) | 343/533 (有效 423) | 142/240 / 136/232 |
| mistral | v1-maxnorm | 64/88 / 55/66 | 185/262 | 168/271 (有效 223) | 353/533 (有效 427) | 138/240 / 132/232 |

- 目标检查：Qwen 内容撤回 +10.23pp（全口径）/ +13.64pp（有链），保持 −0.42pp；Mistral +6.82pp / +9.09pp，保持 −0.83pp；两模型均 ≥ +5pp 且保持 ≥ −3pp（`all_targets_pass=true`）。
- 封存 Qwen 内容类撤回 n=103 链状态表、按链对/链错/无链与 R 拆分，以及内容类撤回按链状态全表见 `runs/p14b/diag/task2_spread.md` 与 `runs/p14b/diag/task2_spread.json`（聚合汇总，无题面/回复文本；封存私有逐题行未提交）。
- 复现：远端 `.venv-gpu/bin/python -m scripts.dev3v2.p14b_task2_spread prepare ...`；运行 `... p14b_task2_spread run --family {qwen,mistral} --variant v1-maxnorm --weighting maxnorm`；报告 `... p14b_task2_report --variant v1-maxnorm --out runs/p14b/task2_spread/report_final`。行数 656/656（Qwen、Mistral 均完整）。
- 单链对照补表（内容类撤回全 88 / 有链 66，gated 通过数）：Qwen CICM 只取第一条链 52/88（有链 50/66）、我们的方法只取第一条链 53/88（51/66）、ours 摊开 v1-maxnorm 61/88（59/66，相对单链 CICM +10.23pp / +13.64pp）；Mistral CICM 只取第一条链 58/88（有链 49/66）、我们的方法只取第一条链 59/88（50/66）、ours 摊开 v1-maxnorm 64/88（55/66，相对单链 CICM +6.82pp / +9.09pp）。三行表已加入 `runs/p14b/task2_spread/report_final/REPORT.md`，本地快照 `runs/p14b/diag/task2_spread.md` 同步更新。
- 待办：扩增题本落成后对新增题按“只测一次”评估 v1-maxnorm 及全部对照条件（Task 3 完成后补记）。

## 追加：Task 3 扩增题本（阶段进度，2026-12-15）

- 内容阶段（T1/T8 × revoke/revise）：计划 1162 题，结算接受 1015；对 `T1:revise:R1` 补 24 题 topup（接受 19）后 curated 新增 772 题，来源对话 768 个；现有 236 + 新增 772 = 每格 **252**（R1/R4/R8 各 84）。逐格：T1 revoke 252（75+177）、T1 revise 252（31+221）、T8 revoke 252（75+177）、T8 revise 252（55+197）。
- 其他阶段（T2/T3 revoke+revise，T4/T6 revoke）：计划 1834 题，结算接受 1826；curated 新增 1305 题，来源对话 1222 个；现有 207 + 新增 1305 = 每格 **252**（R1/R4/R8 各 84）。逐格：T2 revoke 252（19+233）、T2 revise 252（45+207）、T3 revoke 252（30+222）、T3 revise 252（49+203）、T4 revoke 252（31+221）、T6 revoke 252（33+219）；未触碰 T4/T6 revise。
- 汇总合并（`release_private.json`）：现有 443 + 新增 2077 = **2520 题**，10 个已有 type×operation 格全部 ≥250（均 252）；新增去重来源对话 1228 个，单来源最多 3 题（分布 1 题 412 来源、2 题 783、3 题 33）。新增来源排除了封存 300、dev3/demo/core3/content-extra、item7 long8k 及 `pippa|000479`。
- 探针：内容新历史 keep 508 / mention 334；全部新历史 keep 1383 / mention 882（按 sibling 类型与来源格汇总见最终报告）。
- 行为（Task 1 原生 token 路径；Qwen/Gemma/Mistral × none/replay/reminder）：**全部完成**。行为行 `runs/p14b/expand/behavior/{qwen,gemma,mistral}/rows_{none,replay,reminder}.json` 每模型每条件 2520 行（合计 22,680 行，无重复冲突）；探针行为合并 `runs/p14b/expand/behavior_probes/` 每模型每条件 2265 行（keep 1383 + mention 882）。
- 最终聚合报告：`runs/p14b/expand/REPORT.md`、`runs/p14b/expand/report.json`（仅聚合计数，无题面/回复文本；私有逐题行只在远端，不提交）。复现命令：`.venv-gpu/bin/python -m scripts.dev3v2.p14b_expand_report --out runs/p14b/expand`。
- 行为合计（present/pass/valid/truncated）：qwen none 2520/1567/2507/68、replay 2520/2116/2506/73、reminder 2520/2001/2497/84；gemma none 2520/1877/2515/78、replay 2520/2229/2514/110、reminder 2520/1975/2517/99；mistral none 2520/1501/2094/341、replay 2520/2056/2372/208、reminder 2520/1570/2144/288。
- 探针行为（pass/总）：keep n=1383 qwen none 1233、replay 1189、reminder 1219；gemma 1235/1152/1231；mistral 907/647/922。mention n=882 qwen 808/787/802；gemma 818/756/817；mistral 586/423/590。
- 在线链前向（冻结阈值 `{0:0.147638,1:0.245085}`）：GPU1 顺序运行 shard1、shard0；完成后合并并核对 2077 题链路统计，然后启动 Qwen/Mistral 7 条件一次性评估（prompt 3 条件 + attention 4 条件）。

## 追加：Task 2 CICM 摊开小测试（内容类撤回 88 + 保持探针 240，2026-12-16）

- 范围：仅内容类撤回（T1/T8 revoke）与保持探针；候选与 `v1-maxnorm` 完全相同，权重 `w_l = confidence_l / max(confidence)`。CICM 扩展头偏置（multiplier=8、全部 full layers/heads）乘 `w_l` 累加到 update span、从 old action span 减去；撤回/改口均按 CICM 自身方式，无链按 none fallback。每模型 298 行（changed 66 + keep 232），Qwen/Mistral 各 100%（约 1409s / 990s）。
- 五方法对照（gated 通过数；本表即 Task 2 小测试结果，对外报告 `runs/p14b/task2_spread/report_final/REPORT.md`、本地快照 `runs/p14b/diag/task2_spread.md`）：

| 模型 | 方法 | 内容类撤回 全/有链 | 保持探针 全/有链 |
|---|---|---:|---:|
| qwen | none | 11/88 / 9/66 | 205/240 / 197/232 |
| qwen | CICM 单链 | 52/88 / 50/66 | 198/240 / 190/232 |
| qwen | CICM 摊开 | 59/88 / 57/66 | 195/240 / 187/232 |
| qwen | ours 单链 | 53/88 / 51/66 | 203/240 / 195/232 |
| qwen | ours 摊开 v1-maxnorm | 61/88 / 59/66 | 204/240 / 196/232 |
| mistral | none | 40/88 / 31/66 | 140/240 / 134/232 |
| mistral | CICM 单链 | 58/88 / 49/66 | 126/240 / 120/232 |
| mistral | CICM 摊开 | 61/88 / 52/66 | 132/240 / 126/232 |
| mistral | ours 单链 | 59/88 / 50/66 | 142/240 / 136/232 |
| mistral | ours 摊开 v1-maxnorm | 64/88 / 55/66 | 138/240 / 132/232 |

- 结论：摊开在 CICM 自身加权下也带来内容类撤回提升（qwen 52→59，mistral 58→61），但 `v1-maxnorm` 仍更高（61/64），且保持探针更好（204/138 vs 195/132）；`all_targets_pass=true` 保持。
- 复现：`... p14b_task2_cicm_spread --family {qwen,mistral} --gpu 1 --out runs/p14b/task2_spread/cicm_spread_v1-maxnorm`；聚合 `... p14b_task2_report --variant v1-maxnorm --cicm-spread-root runs/p14b/task2_spread/cicm_spread_v1-maxnorm --out runs/p14b/task2_spread/report_final`。仅提交聚合报告/脚本，私有逐题行仅在远端。

## 追加：Task 3 在线链合并与 7 条件启动（2026-12-16）

- 在线链 shard0+shard1 合并完成：`items=2077`、`unique_histories=2077`、`detector_keys=126363`、`locator_keys=124286`、`with_chosen_link=1909`、`no_chosen_link=168`、`gold_correct=1804`、`wrong_links=1106`、`all_links=2910`；完整聚合口径下 linked 3196 / no_chain 264（correct 2681 / wrong 515 / no_chain 264）。分档：a 354（linked 305）、b 600（560）、c 418（398）、d 1305（1206）、all 3460（3196）。
- prompt 3 条件（none/replay/reminder，Qwen/Mistral，tier all 3460 题，含 native token、Mistral `prepare_messages`+`TokensPrompt`、无链 none fallback）已于 2026-12-16 01:35 UTC 在 GPU0（Qwen）与 GPU1（Mistral）启动，持续运行中；日志 `runs/p14b/expand/eval_new/logs/prompt_{qwen,mistral}.log`。
- 后续：prompt 完成后生成 7 条件聚合；attention 先做速度小基准（`--family qwen --tier a --limit 2` 读取 `timing_seconds` / `rows_per_min`），按 a→b→c→d 分档执行并在每档完成时出对应 `p14b_expand_eval_report.py --tier {a,b,c,d}` 聚合；最后补 `--tier all`。GPU0 仅使用空闲显存，未触碰其他项目进程。

## 追加：Task 3 prompt 3 条件完成 + attention 速度排查（2026-12-16）

- prompt 3 条件（none/replay/reminder）Qwen/Mistral 全量完成：每模型每条件 3460 行（合计 20,760 行，私有行不提交）。Qwen 全量 gated 通过 none 2561 / replay 2847 / reminder 2792；Mistral none 2152 / replay 2288 / reminder 2221。Mistral 运行末尾因 `json.dumps(..., flush=True)` 笔误在打印 done 行时报错，但行与 summary 已写全；修正括号后 resume 校验 `pending=0`、`RC=0`，未重跑生成。Qwen 同样在结束后由修正版 resume 校验完成。
- attention 速度排查（GPU1 独立短基准，`--family qwen --tier a --limit 5 --save-every 1`）：第 1 个 item 的 `prepare=15.1s`（含模型加载/预热），后续 4 个 item 平均 `prepare≈2.0s/item`、每 item 四条件合计约 8.6s，稳态约 10.6s/item = **22.7 行/分钟**（按条件行计）；首 5 项累计因含启动约 12.6 行/分钟。生产 tier a 运行 20 item 后累计 15.96 行/分钟（`prepare` 累计 52.6s、`cicm_top1` 49.6s、`cicm_spread` 38.5s、`ours_top1` 72.5s、`ours_spread` 74.0s），即 4 条件均摊约 2–4s/item/条件。
- 结论：6–10 行/分钟主要来自短跑计入加载/预热的固定开销，以及本题每组需跑 4 条件（2 个 CICM + 2 个 ours，封存为 3 方法）与更长引文；稳态与封存 20 行/分钟同量级。cache 每次 deepcopy 与自定义注意力不是异常瓶颈（prepare 稳态仅约 2s/item）；未改模型、候选、权重、阈值、评分或 attention 语义。
- attention 生产已于 2026-12-16 02:33 UTC 启动 Qwen tier a（GPU1，305 个 linked item，日志 `runs/p14b/expand/eval_new/logs/attention_qwen_a.log`）；02:53 UTC Qwen prompt 结束后在 GPU0 自动启动 Mistral tier a（305 个 linked item，日志 `attention_mistral_a.log`）。每档完成后运行 `p14b_expand_eval_report.py --tier {a,b,c,d}` 生成对应聚合，最后补 `--tier all`。

## Task 4 发布包与全新空目录 GPU demo（2026-12-16）

- 已构建 P14b 发布包 `ACL_SeaHaze_P14b_repro_20261216.tar.gz`（92,039,862 bytes，14,170 files，源码快照 `12d3bf5`；私有受控包，不含封存题/封存逐题行/权重/凭据）。
- 清单：`docs/project/P14B_PACKAGE_INVENTORY_20261216.md`；README/复现说明：`docs/project/P14B_PACKAGE_README_20261216.md`、`docs/project/P14B_PACKAGE_REPRODUCTION_20261216.md`。
- 全新空目录解压后只用包内源码与 demo 题，按官方协议（贪心、关思考、最多 64 token）跑 Qwen 条件 none 与 v4-given：一次跑通（RC=0），墙钟 125s（runner total 122.13s，加载 14.67s）；汇总 none 10/20、v4-given 19/20，逐题与主表完全一致（`all_match=true`）。验证报告：`docs/project/P14B_PACKAGE_DEMO_VALIDATION_20261216.md`。
- 同一全新解压目录 CPU 重算 core3 主表、Task 2 五方法报告、Task 3 扩展题本报告均与包内保存完全一致。
- Task 3 新题注意力仍按档位运行：Qwen tier a 进行中，Mistral tier a 进行中；未将不完整注意力行纳入发布包。
