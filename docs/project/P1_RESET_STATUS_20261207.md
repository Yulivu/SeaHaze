# P1 ReSet 第一周现场记录

日期：2026-12-07（Asia/Shanghai）

任务书：`docs/project/P1_ReSet_第一周总任务书_20261207.md`

代码提交：`d90e114`（远端的 `main` 已快进到该提交）

## 已完成

### S0

- 恢复包预检通过；远端恢复 `runs` 和旧 `projects/ACL_SeaHaze`。
- 全量本地测试通过。
- S34 恢复自检：`none 20/20`、`VS-P 20/20`，合计 `40/40`。
- Qwen、Gemma、Mistral 三个 vLLM smoke 均为 `10/10` 非空。

### S1

- 从 446 条封存 v3 题中抽取 120 条，四组各 30 条，种子 `20261207`。
- `none` 和 `latest` 共 240 个接口 job；只完成了输入准备，未调用外部 API。

### S2

- PIPPA：`16,832` 段，`382,071` 条用户消息，`40,672` 条候选。
- Qwen 分类完成 `40,672/40,672`，失败 0。
- 类别计数：A `2,323`、B `7,149`、C `784`、D `27,019`、E `3,397`。
- A 子类：persona_fact `1,187`、content_boundary `624`、tone `262`、format_style `121`、address `76`、other `37`、language `10`、length `6`。
- C：revoke `520`、revise `264`；L0 `529`、L1 `170`、L2 `33`、L3 `52`。
- 对话级：base `6,547`；含 A 的 base `1,152`；含 C 的 base `515`；有链接 prior-A 后 C 的 base `147`；链接变化记录 `325`。
- C 到前序设定的滞后分位数：p10 `2`、p50 `30`、p90 `223.6`。

### S3

- 短语表结构检查完成。
- PIPPA 词面出现检查最终 `passed: true`、`issue_count: 0`。
- T5/T6 是语言代码和数字长度，不做普通词面出现检查，保留结构检查和 PIPPA 审计的其余部分。

### S4

- 合格 PIPPA 对话：`2,225`；排除以前使用过的 `504`；未用合格 `1,721`。
- dev/sealed 切成 `372 / 1,349`；dev 长度桶实际为 8K `313`、16K `46`、32K `13`，没有人为强行平衡。
- 加权 items v3：`1,206` 题、显式孪生 `93`；类型计数 T1 `217`、T2 `98`、T3 `134`、T4 `154`、T5 `55`、T6 `51`、T7 `221`、T8 `276`。
- v3 操作：keep `280`、mention `262`、revise `291`、revoke `270`、control `103`。
- v3 含糊程度：L0 `416`、L1 `398`、L2 `354`、L3 `38`；R1 `257`、R4 `493`、R8 `456`。
- 更新生成：输入 `1,206`，最终 `602`；574 个占位更新解决 `266` 个，掉题 `604`。这是未达到 dev ≥ 1,200 的主要原因。
- 基础率筛选：`33` 个类型×操作格子中 `5` 个超过 10% 被剔除；最后保留 `489` 题。
- demo 最终 `189` 题；所有保留格子至少 3 题。dev 总题数未达关口，按任务书记录偏离后继续。
- 被剔除格子：T6:mention、T7:keep/mention/revise/revoke。

### S4a 细线

- 使用 uniform v2，选中 30 题；R=1、8K、T1/T3/T6，L0/L2。
- 更新生成保留 `28/30`；2 题在 10 次后仍不合格而放弃。
- Qwen none：`28/28` 状态正常；T1 规则位 `3/8`，T3 `1/7`，T6 `3/13`；保持 `2/8`，提及 `1/8`，撤回 `4/7`，修改 `0/5`。

### S4 判官与真实性

- 生成消息判官：`211` 条，三票一致/争议由统一脚本判定。
- Qwen yes/no：`113/98`；Gemma `143/68`；Mistral `128/83`。
- 三票 accepted `142`、disputed `19`；按操作：mention accepted `37/58`、revise `29/57`、revoke `76/96`。
- 两两一致率：Gemma–Mistral `0.910`，Gemma–Qwen `0.858`，Mistral–Qwen `0.929`；Fleiss kappa `0.788`。
- 真实性检查：真实与生成各 153 条，Qwen 27B 文本隐状态均值池化 + 逻辑回归，测试 AUC `1.000`。两类长度中位数分别为 `17` 和 `15` 词。
- 由于首次指定的 Hugging Face 句向量模型无法联网加载，改用已下载的 Qwen 27B；这是偏离记录，不是重新调参。

### S5

- 三个模型均在保留的 489 题上跑 `none` 和 `latest`，每个模型 `978/978` 状态正常。
- 全量 none / latest 有效门后总体正确率：

| 模型 | none | latest | latest−none（对话重抽样 95% CI） | invalid(none) |
|---|---:|---:|---|---:|
| Qwen | 0.313 | 0.317 | +0.004 [−0.020, +0.027] | 0.329 |
| Gemma | 0.380 | 0.382 | +0.002 [−0.012, +0.016] | 0.268 |
| Mistral | 0.297 | 0.297 | +0.000 [−0.015, +0.015] | 0.325 |

- 判官 accepted 子集（420 题）none / latest 有效门后总体正确率：

| 模型 | none | latest | latest−none 有效门 CI |
|---|---:|---:|---|
| Qwen | 0.317 | 0.326 | +0.010 [−0.012, +0.033] |
| Gemma | 0.414 | 0.421 | +0.007 [−0.007, +0.022] |
| Mistral | 0.300 | 0.298 | −0.002 [−0.019, +0.015] |

- T8 的 4 词有效门导致 1 词人设值回答大量无效；这是任务书门槛的直接结果，没有事后改门。

### S6a

- 从 demo 分层抽出 60 题：撤回/修改各 20，保持/提及各 10；覆盖 T1–T6、T8。
- 冻结 given-position smoke 通过：1 条撤回题的 none/v4-given/explicit 三行都成功生成。
- 40 道撤回/修改题的 given-position 结果：

| 条件 | 有效门后总体 | 撤回 | 修改 | invalid |
|---|---:|---:|---:|---:|
| none | 11/40 | 10/20 | 1/20 | 15% |
| v4-given | 23/40 | 19/20 | 4/20 | 7.5% |
| explicit | 12/40 | 11/20 | 1/20 | 15% |

- v4-given 相对 none 明显改善，但修改题仍弱。
- 自动 v4（冻结 D-1 在新 schema 上）尚未接通；given-position 不能冒充 auto。保持/提及也没有强行套用只对“旧设定→更新”定义的给定位置推送。

### S6a 完成版

- 冻结 D-1 已接到新 schema：前 2 名、`s > -2.0`、consistency filter、自动行为段。
- S6a 60 题扫描 `3,162` 条历史用户消息，生成 `6,144` 个 J1 对。
- 变更题精确配对命中 `9/40`、目标设定命中 `14/40`；保持 `9/10`、提及 `9/10` 有检出。
- 60 题同次 HF 运行完成：none `18/60`、v4-auto `20/60`、v4-given `31/60`，有效门后分别为 `0.300 / 0.333 / 0.517`。
- 判定：v4-auto 仅提升 `3.3` 个百分点，v4-given 提升 `21.7` 个百分点，脚本判为 `detection_gap`，按冻结规则进入完整 S6b。

### S6b

- 300 题分层子集：mention `64`、keep `76`、revoke `69`、revise `78`、control `13`。
- 冻结 D-1：扫描 `15,771` 条用户消息，生成 `30,642` 个 J1 对；变更题精确配对命中 `43/147`。
- 同次 HF 运行已完成 `none / explicit / v4-auto / v4-given / VS-inf / InstABoost-auto` 六条件。
- vLLM 同次运行完成 `none / latest`；batched ledger 完成 300 题，15,771 次清单调用，36 条 JSON 解析失败按预案保留旧清单继续。
- 有效门后总体：

| 条件 | 题数 | Gated | Invalid | 中位词数 |
|---|---:|---:|---:|---:|
| none | 300 | 0.327 | 21.0% | 8 |
| latest | 300 | 0.333 | 22.0% | 7 |
| explicit | 300 | 0.353 | 20.3% | 8 |
| ledger | 300 | 0.397 | 19.3% | 8 |
| v4-auto | 300 | 0.350 | 18.3% | 11 |
| v4-given | 300 | 0.460 | 16.3% | 9 |
| VS-inf | 300 | 0.343 | 16.0% | 11 |
| InstABoost-auto | 300 | 0.343 | 21.3% | 8 |

- 配对差相对 none：ledger `+0.070 [0.026, 0.113]`，v4-given `+0.133 [0.093, 0.176]`；v4-auto `+0.023 [-0.025, 0.076]`，区间跨 0。
- 尚未接通的 S6b 条件：rewrite-auto、CICM-original-auto、CICM-extended-auto。没有把未运行条件写进主表。

### S7 API 适配

- `ProviderConfig.from_cc_switch` 已能按 `app_type=codex,name=OpenAI API` 只读读取 provider，不打印或落盘 key/base URL。
- Luna Chat Completions 请求已改为省略 temperature、使用 `max_completion_tokens=64`，并保留 prompt/completion usage 与空回复、过滤、拒答、错误状态。
- 用户已明确授权正式调用。单题 smoke 后完成 120 题 × 2 条件，共 240 次调用；修正后的正式运行 `240/240 ok`，无 empty/filter/refusal/error。
- API usage：输入 1,215,695 tokens，输出 7,029 tokens。
- none 目标分 `5/60`（revoke `0/30`、revise `5/30`）；latest `12/60`（revoke `1/30`、revise `11/30`）。
- latest−none 目标差 `+0.0667`，95% 区间 `[0.0250, 0.1167]`，按 106 个基础对话重抽样。
- S7 demo 用原有 189 题加 11 题分层补充到 200；none/latest 共 400 次调用，`400/400 ok`。
- S7 usage：输入 2,331,428 tokens，输出 11,648 tokens。
- S7 none gated `0.360`，latest `0.390`；latest−none `+0.030`，95% 区间 `[-0.0306, 0.0922]`。

### S9

- v4.1 聚合注意力实现和单元测试已完成。
- Ji R=8 的 `none / VS-inf / v4 / v4.1` 同次运行已启动；截至记录时完成 20/201 题、80/804 行，GPU1 正常。
- dev2 的 v4/v4.1 对照尚未开始，等 R=8 先完成。

## 偏离记录

1. PIPPA dev 的 8K/16K/32K 桶未强行平衡，实际分布严重偏向 8K。
2. 生成更新保留率只有 `266/574`，开发集关口 `489 < 1,200` 未通过，按任务书继续而不是伪造题数。
3. S4a 使用 uniform v2 而不是加权 v3，因为 v3 的 T1/T3/T6 撤回格不足；S4a 限制为 L0/L2。
4. T5/T6 的短语表审计只做结构检查，不做普通词面出现检查。
5. 真实性检查的下载模型不可达，改用已下载 Qwen 27B 的均值池化隐状态。
6. 判官首 token 读取使用 vLLM `logprob_token_ids` 精确请求 yes/no 类，而不是 top-k logprob；这是接口实现选择，不改变分数定义。
7. 所有 GPU 命令只设置 `CUDA_VISIBLE_DEVICES=1`；没有检查或干预 GPU0。
8. S4 基础率筛选和 S5 判官 accepted 掩码均保留全量结果，另存掩码子集，不覆盖原始分数。
9. Ledger 原先逐条串行实际速度过慢，改为跨题按历史步骤批处理；每题内仍严格按消息顺序更新。解析失败 36 条，保留旧清单继续。
10. 原 ledger 插入第二个 system 消息会被 Qwen 模板拒绝；改为把清单合并进首个 system 消息，协议内容和历史原文不变。
11. S6b 的 rewrite-auto 与 CICM 两个条件本次尚未运行，主表明确留空，不伪造。
12. Luna 默认调用会把 64 个 completion tokens 全用作 reasoning tokens，导致可见内容为空；经单题诊断改用 provider 支持的 `reasoning_effort=none`，随后以统一配置重跑全部 240 条。

## 下一步

1. 等 S9 R=8 完成并读四条通过线；通过则跑 dev2 v4/v4.1。
2. 补 rewrite-auto、CICM-original-auto、CICM-extended-auto。
3. 生成 S6b/S8 最终聚合报告。
4. 用户明确说“开始跑 API”后，先跑 Luna 1 题 × none/latest。
5. 完成本轮代码提交并同步远端 checkout。

## 数据纪律

本记录只包含聚合计数、比例和运行元数据；没有粘贴对话、prompt、回复、目标、更新、改写或 judge 原文，也没有计算或报告 SHA256。
