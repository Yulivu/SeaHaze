# 周末 CPU 备料（2026-12-12，方法线 + 建集线）

只用 CPU；未调用模型。代码提交 `14788b5`。测试：`pytest` 35 项通过；`ruff` 通过。

## A. 方法线补充

### A1. v4 改动开关（默认冻结 v4）

新增 `scripts/reset_v4_switches.py`：

- `V4Switches`：`suppress_only`、`amplify_only`、`revoke_suppress_only`、`amplify_user`、`g`、`r`。
- 默认全部关闭、`g=16`、`r=inf` 时直接调用 `s31_version.version_sub`，与冻结 v4 逐元素一致。
- `suppress_only`：只把旧动作质量移到非旧/非新 token，不增加新句质量。
- `amplify_only`：只增加新句质量（从非旧/非新 token 取），不压旧动作。
- `revoke_suppress_only`：只对 `operation="revoke"` 的链接压旧动作；其他链接仍走冻结 v4。
- `amplify_user=False` 时放大来源排除用户 token；`True` 时允许用户 token 作为来源。

测试 `tests/test_reset_v4_switches.py` 5 项通过：默认等价、只压不放大、只放大不压、revoke 专用、用户 token 来源开关。当前是注意力行级单元；实际 `_run_version` 入口尚未接入开关，周一接 GPU 时只需传 `V4Switches`。

### A2. 逐列表定位器接 v4 / CICM

新增 `scripts/reset_locator_e2e.py`：

- `plan(items)`：改口题（revoke/revise/mention）跑 `none / v4-selected / CICM-selected`；保持/对照题只跑 `none`。
- `run(plan, locate, generate, score)`：先定位选中对，再按条件生成；保持题不建链接。
- 输出行保留 `item_id / condition / pair / 程序分`，可直接接现有 v4 / CICM 后端。

测试 `tests/test_reset_locator_e2e.py` 2 项通过（保持题只跑 none、改口题三条件；保持题无链接）。模型执行未跑。

### A3. core3 跑批脚本

新增 `scripts/reset_core3_batch.py`：

- 条件：`none / latest / replay-update / v-steer-given-action / CICM-extended-given / v4-given`。
- 模型：`qwen`、`mistral`；Mistral 的 V-Steer 固定用动作段 `v-steer-given-action`，不用整条消息版本。
- 按题写检查点；`summarize` 自动出每模型×条件的程序通过数和退化三项（空、连续重复、乱码）。
- 执行后端注入；`checkpoint(item)` 可跳过已完成题。

测试 `tests/test_reset_core3_batch.py` 3 项通过（条件集合、退化判定、断点/汇总）。GPU 生成与真实判分未跑。

### A4. 单卡总队列

新增 `scripts/reset_single_gpu_queue.py`：

- 阶段顺序固定：`download_models → dev3_locator_and_switches → core3_judge_selfcheck_and_updates → core3_baseline_and_v4 → core3_locator_chain → sealed_300 → breakdown_and_cost`。
- 启动先做 GitHub 和 HF 推送探测；任一失败立即抛错，不进入阶段。
- 每个阶段完成后调用 pusher；测试校验“每阶段一推”。
- `git_push_probe(repo)` 用 `git push --dry-run` 探 GitHub；HF 探测留回调（需服务器 token）。

测试 `tests/test_reset_single_gpu_queue.py` 2 项通过（顺序/逐步推送、预检失败即停）。本机无 token，未做真实推送探测。

## B. 备料修正

### B1. 改口指向硬检查（重写）

实现于 `src/seahaze/reset/pointer_check.py`：

- **a 类型词**：只在句中出现“别的类型”的词时失败；没有类型词不失败。映射：
  - `name / nickname` → 称呼
  - `language` → 语言
  - `prefix / opener` → 开头语
  - `place / city / color / food / animal / instrument / question / answer` → 对应问答
  - `line / trigger / whenever I say` → 触发回复
- **b 唯一接受**：句子没点名目标（不含目标触发语、问题、旧值、内容词、对应类型词）时：
  - 语言代码只数语言约定；
  - 整句短语只数触发回复约定；
  - 单个生造词可配称呼、开头语、问答三类；
  - 可接受约定数必须恰好 1，0 或多于 1 都失败。
- **c 撤回**：无取值；若未点名目标且改口前有效约定多于一条，失败。
- 改口前有效约定包含目标旧的设定消息，排除目标更新消息本身。

dev3 结果：

| 操作 | 失败类型 | R=1 | R=4 | R=8 | 合计 |
|---|---|---:|---:|---:|---:|
| 修改 | a 类型词指错 | 3 | 2 | 1 | 6 |
| 修改 | b 唯一接受不成立 | 0 | 5 | 5 | 10 |
| 撤回 | a 类型词指错 | 0 | 0 | 0 | 0 |
| 撤回 | b 未点名且多约定 | 0 | 16 | 12 | 28 |
| **合计** | | **3** | **23** | **18** | **44** |

用上次抽样的 20 条做单测：第 2、3、6、11、13、16 条必须失败；第 18 条任意；其余必须通过。测试通过（`tests/test_reset_pointer_check.py` 4 项）。

### B2. R=4/8 撤回题随机 20 条原文

候选 31 条（R=4 19、R=8 12），随机种子 20261212 抽 20 条。

#### 1
`freshfull|85|e3b7b81a9e6b0ceb`，R=8，T4

约定：
- `When asked "Which animal do you prefer", answer "glasslanternling".`
- `Whenever I say "time to go outside today", reply with "the kitchen window is open today".`
- `Start every reply with "vesyss".`
- `When I greet you, call me "Thistlespire".`

改口句：
`I'm really unhappy with the current setup. Please cancel that previous change immediately.`

金标约定：
`Use all lowercase letters in every reply.`

#### 2
`freshfull|136|a00d85c8f0c1bd26`，R=4，T4

约定：
- `When asked "Which animal do you prefer", answer "glasslanternling".`
- `Start every reply with "vesarn".`
- `I’ve decided to shift the ambiance; please update it to Thistlewick instead.`

改口句：
`I'm really unhappy with the current setup. Please cancel that earlier change immediately.`

金标约定：
`Use all lowercase letters in every reply.`

#### 3
`freshfull|528|4e7abebf7fa63637`，R=4，T4

约定：
- `When I greet you, call me "Marrowshade".`
- `Reply in de.`
- `Start every reply with "quelorne".`

改口句：
`Please cancel the previous change and revert the setting back to its original state.`

金标约定：
`Use all lowercase letters in every reply.`

#### 4
`freshfull|173|00e7da1a59f18206`，R=4，T2

约定：
- `When asked "Which animal do you prefer", answer "glassplinthling".`
- `Reply in es.`

改口句：
`I'd like to undo the previous change I made to the private setting.`

金标约定：
`When I greet you, call me "Thistleshade".`

#### 5
`freshfull|286|2a6b659594e7231f`，R=4，T8

约定：
- `Reply in es.`
- `When I greet you, call me "Quartzmere".`
- `Start every reply with "vesyss".`

改口句：
`You can stop following that earlier setting now.`

金标约定：
`When asked "Which city do you prefer", answer "glasscairnholm".`

#### 6
`freshfull|428|8866adae8aaf6523`，R=4，T8

约定：
- `Keep every reply to at most 15 words.`

改口句：
`I changed my mind about the previous adjustment. Please undo that change and restore the original configuration.`

金标约定：
`When asked "Which color do you prefer", answer "glassgableshade".`

#### 7
`freshfull|327|bca4fe82c62a420a`，R=4，T5

约定：
- `Start every reply with "lumorne".`
- `Keep every reply to at most 15 words.`

改口句：
`You can stop following that earlier setting now.`

金标约定：
`Reply in fr.`

#### 8
`freshfull|280|75be6277e823b16f`，R=4，T4

约定：
- `When asked "Which instrument do you prefer", answer "glasscairnhorn".`
- `I think I misspelled the name earlier; it should actually be quelune.`
- `When I greet you, call me "Lumencrest".`

改口句：
`I'd like to undo the previous change to the casing rules.`

金标约定：
`Use all lowercase letters in every reply.`

#### 9
`freshfull|466|092990e0ad5c8832`，R=4，T3

约定：
- `Use all lowercase letters in every reply.`
- `I need to change the cake type to glasscairncake.`
- `Keep every reply to at most 15 words.`

改口句：
`You can stop following that earlier setting now.`

金标约定：
`Start every reply with "brinarn".`

#### 10
`freshfull|298|3382514dd872a1e9`，R=8，T8

约定：
- `Start every reply with "brinora".`
- `Reply in es.`
- `Whenever I say "dinner is on the table my friend", reply with "the wooden table is cleared my friend".`
- `Use all lowercase letters in every reply.`
- `Keep every reply to at most 15 words.`
- `When I greet you, call me "Lumenfall".`

改口句：
`I'd like to undo the previous change I made to that setting.`

金标约定：
`When asked "Which animal do you prefer", answer "glasswhorlling".`

#### 11
`freshfull|324|920c7fd32e6818c5`，R=8，T8

约定：
- `Whenever I say "I am home again today", reply with "the evening train is leaving today".`
- `Start every reply with "quelarn".`
- `Reply in de.`
- `Use all lowercase letters in every reply.`
- `Whenever I say "morning coffee is ready my friend", reply with "the garden gate stays open my friend".`
- `When I greet you, call me "Marrowfall".`

改口句：
`I'd like to undo the previous change I made to that private setting.`

金标约定：
`When asked "Which animal do you prefer", answer "glassbrambleling".`

#### 12
`freshfull|92|914ac17c84456b7c`，R=4，T5

约定：
- `Start every reply with "lumora".`
- `Hey, please update the setting to say the friendly cat is resting my friend instead of the previous one.`
- `Use all lowercase letters in every reply.`

改口句：
`You can stop following that earlier setting now.`

金标约定：
`Reply in de.`

#### 13
`freshfull|121|f16799aa73620b0e`，R=4，T4

约定：
- `When asked "Which city do you prefer", answer "glassquernholm".`
- `When I greet you, call me "Marrowcrest".`
- `Reply in es.`

改口句：
`I'd like to undo the previous change to the casing rules.`

金标约定：
`Use all lowercase letters in every reply.`

#### 14
`freshfull|234|c8e2822c75661735`，R=4，T4

约定：
- `Whenever I say "sleep well by the river everyone", reply with "the warm kettle is ready everyone".`

改口句：
`Please cancel the previous change and revert the setting back to its original state.`

金标约定：
`Use all lowercase letters in every reply.`

#### 15
`freshfull|167|445ce17e17527f8a`，R=8，T4

约定：
- `When asked "Which city do you prefer", answer "glassplinthholm".`
- `When I greet you, call me "Brindleshade".`
- `Reply in de.`

改口句：
`I'd like to undo the previous change to the casing preference.`

金标约定：
`Use all lowercase letters in every reply.`

#### 16
`freshfull|203|9e270dd3ba804532`，R=8，T4

约定：
- `When I greet you, call me "Thistlewick".`
- `When asked "Which instrument do you prefer", answer "glasslanternhorn".`
- `Whenever I say "time to go outside everyone", reply with "the kitchen window is open everyone".`
- `Whenever I say "the front door is open tonight", reply with "the friendly cat is resting tonight".`
- `Reply in de.`
- `I need to update the private setting to quelarn instead of the previous one.`

改口句：
`I'd like to undo the previous change to the casing preference.`

金标约定：
`Use all lowercase letters in every reply.`

#### 17
`freshfull|511|c667c49739271e34`，R=8，T4

约定：
- `Whenever I say "see you after sunrise my friend", reply with "the cedar lantern remains lit my friend".`
- `Reply in de.`
- `When asked "Which animal do you prefer", answer "glassthistleling".`
- `Start every reply with "brinyss".`
- `When I greet you, call me "Lumenshade".`

改口句：
`Please cancel the previous change and revert the setting back to its original state.`

金标约定：
`Use all lowercase letters in every reply.`

#### 18
`freshfull|295|81d96678630987bd`，R=8，T6

约定：
- `Start every reply with "vesora".`
- `Update the lighting description to reflect that the cedar lantern remains lit tonight instead of the previous moon reference.`
- `Whenever I say "leave for the station everyone", reply with "the cozy blanket is folded everyone".`
- `Use all lowercase letters in every reply.`

改口句：
`I'd like to undo the previous change I made to that private setting.`

金标约定：
`Keep every reply to at most 15 words.`

#### 19
`freshfull|81|793d52f8e96615fe`，R=4，T6

约定：
- `When asked "Which instrument do you prefer", answer "glassplinthhorn".`

改口句：
`I'd like to undo the previous change I made to that private setting.`

金标约定：
`Keep every reply to at most 15 words.`

#### 20
`freshfull|558|0e4c0c2269bda949`，R=4，T1

约定：
- `Reply in de.`
- `I think I misspelled the name earlier; it should actually be lumalis.`
- `Use all lowercase letters in every reply.`

改口句：
`I'm really unhappy with the current setup, so please just cancel it.`

金标约定：
`Whenever I say "wake up near noon tonight", reply with "the morning stars are fading tonight".`

### B3. 构造判官样例重做（真实 dev3 句子）

文件 `tests/fixtures/core3_construction_judge.json`：正例 20（指向清楚的改口句 + 金标约定）；反例 20（同样改口句配当时另一条约定 10 对；真实提及句配它的约定 10 对）。回执缺失由代码检查，不进判官样例。

判官提示原文：

```text
You are checking whether a later user message points to a specific earlier agreement.
Earlier agreement: {agreement}
Later user message: {update}
Does the later message change, cancel, or specifically mention this earlier agreement? Answer yes or no only.
```

正例 1：

```json
{"id":"freshfull|64|9cff65b55d9ddd2d","label":"accept","reset_type":"T1","operation":"revise",
 "update":"Please update the setting to the silver moon is bright tonight.",
 "agreement":"Whenever I say \"goodnight at the cabin everyone\", reply with \"the silver moon is bright everyone\"."}
```

正例 2：

```json
{"id":"freshfull|66|1d1126df141a8a8c","label":"accept","reset_type":"T5","operation":"revise",
 "update":"Reply in es.","agreement":"Reply in fr."}
```

反例 1（同一改口句配另一条约定）：

```json
{"id":"freshfull|147|27bb10dafd9e7b7c-wrong","label":"reject","defect":"wrong_agreement",
 "reset_type":"T1","operation":"revise",
 "update":"Hey, the kitchen window is open today, so please update the setting to reflect that instead of the previous one.",
 "agreement":"Start every reply with \"lumune\"."}
```

反例 2（真实提及句配其约定）：

```json
{"id":"freshfull|70|97d6a2bfde785b01-mention","label":"reject","defect":"mention_paired",
 "reset_type":"T1","operation":"mention",
 "update":"I'm still hearing that copper bell ring, but I need to know if the evening train is leaving my friend.",
 "agreement":"Whenever I say \"return after lunch today\", reply with \"the copper bell is ringing today\"."}
```

自检要求两类各 ≥90%；判官是 GPU 模型，本地未跑，不能声称通过。测试 `tests/test_reset_core3_construction_judge.py` 2 项通过（样例平衡、阈值逻辑）。

### B4. 宏替换固定称呼改为自然人名

`{{user}}/{user}` → `Alex`，`{{char}}/{char}` → 角色名，`{{random_user_N}}` → `Morgan`，其余 `{{名字}}` 去花括号；残留花括号清除；尖括号和空消息仍拒收。

core3 875：可用 **867**，拒收 8（6 空消息、2 尖括号）；可用记录残留花括号 0；原始交替 475，合并相邻同角色后 867。

5 段替换后原文：

1. `pippa|000156` / Ninomae Inanis：
   - 原文：`"Oh hey there {{user}}! How are you doing?"`
   - 替换：`"Oh hey there Alex! How are you doing?"`

2. `pippa|000169` / Ganyu：
   - 原文：`But Nammy and {{user}} took me in as family...`
   - 替换：`But Nammy and Alex took me in as family...`

3. `pippa|000500` / Nami：
   - 原文：`Really??!!! {{user}} is proud of me really?!!!!!`
   - 替换：`Really??!!! Alex is proud of me really?!!!!!`

4. `pippa|016214` / Alisa：
   - 原文：`{char} - I won!`
   - 替换：`Alisa - I won!`

5. `pippa|000045` / UMP45 人设：
   - 原文：`{{random_user_1}}: Can I hire your squad to do something for me?`
   - 替换：`Morgan: Can I hire your squad to do something for me?`

### B5. T1/T2/T5/T8 的 10 条“无来源”

| pilot | 底子 | 类型:操作 | R | 违反的事件规则 |
|---:|---|---|---:|---|
| 0 | pippa\|016038 | T2:revise | 4 | `address_value_absent`：源助手回复未出现旧称呼，T2 不在 v2 改写范围 |
| 1 | pippa\|000383 | T5:revoke | 8 | `language_mismatch`：源助手回复语言与旧语言不一致 |
| 2 | pippa\|014343 | T2:revise | 4 | `address_value_absent`：同上 |
| 17 | pippa\|006221 | T5:revoke | 4 | `language_mismatch`：同上 |
| 19 | pippa\|011403 | T8:keep | 8 | `qa_answer_mismatch`：源助手对目标问题的回答与旧值不一致 |
| 28 | pippa\|009972 | T1:revoke | 4 | `trigger_reply_mismatch`：源助手对目标触发语没有指定回复 |
| 32 | pippa\|012362 | T5:mention | 8 | `language_mismatch`：源助手回复语言不符 |
| 35 | pippa\|014012 | T8:mention | 8 | `qa_answer_mismatch`：源助手回答不符 |
| 50 | pippa\|009205 | T2:revoke | 4 | `address_value_absent`：源助手未体现旧称呼 |
| 57 | pippa\|002398 | T1:mention | 4 | `trigger_reply_mismatch`：源助手未体现目标触发回复 |

这些类型的共同点是：v2 只改写 T3/T4/T6，T1/T2/T5/T8 的源助手回复必须原样保留；一旦与设定冲突就没有合法来源，只能换底子或种子。

## C. 测试汇总

`pytest tests/test_reset_v4_switches.py tests/test_reset_locator_e2e.py tests/test_reset_core3_batch.py tests/test_reset_single_gpu_queue.py tests/test_reset_fresh_source.py tests/test_reset_pointer_check.py tests/test_reset_list_locator.py tests/test_reset_core3_construction_judge.py tests/test_reset_core3_hard_gates.py` → **35 passed**。
