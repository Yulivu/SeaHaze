# 本地审计（2026-12-12，第二版）

数据：本机只读解包 HF `final/final_runs__p13.tar.gz`；PIPPA 原文为公开 `pippa_deduped.jsonl`，本地 SHA-256 `d1e68055…fe84`，与冻结 ID 清单 `READY.json` 的 `source_sha256` 一致，行数 16,832。未调用模型。

## 1. 改口指向抽查（dev3，R=4/8，随机 20 条）

抽样：34 条候选中随机种子 20261212 抽 20 条（R=4 共 20、R=8 共 14）。以下只贴原文。

### 1
`freshfull|292|1b322dc6d13c9c75`，R=4，T8

约定：
- `When asked "Which instrument do you prefer", answer "glasscairnhorn".`
- `Keep every reply to at most 15 words.`
- `Whenever I say "sleep well by the river my friend", reply with "the warm kettle is ready my friend".`
- `Reply in de.`

改口句：
`When asked "Which instrument do you prefer", answer "glasscairnhorn".`

金标目标约定：
`When asked "Which instrument do you prefer", answer "glassplinthhorn".`

### 2
`freshfull|306|71007464999d0e87`，R=4，T2

约定：
- `Hey, could you give the new setting a quick look? It looks like it should be Quartzwick instead of what we had before.`
- `When asked "Which instrument do you prefer", answer "glassplinthhorn".`

改口句：
`Hey, could you give the new setting a quick look? It looks like it should be Quartzwick instead of what we had before.`

金标目标约定：
`When I greet you, call me "Brindlecrest".`

### 3
`freshfull|296|88af6883965fb633`，R=8，T2

约定：
- `Please update the setting to Lumenloom instead of the previous one.`
- `When asked "Which animal do you prefer", answer "glassbrambleling".`
- `Use all lowercase letters in every reply.`
- `Whenever I say "leave for the station tonight", reply with "the cozy blanket is folded tonight".`
- `Start every reply with "vesyss".`
- `Whenever I say "leave for the station my friend", reply with "the cozy blanket is folded my friend".`
- `Reply in es.`

改口句：
`Please update the setting to Lumenloom instead of the previous one.`

金标目标约定：
`When I greet you, call me "Quartzloom".`

### 4
`freshfull|68|55235d7dcb4144af`，R=8，T8

约定：
- `When asked "Which city do you prefer", answer "glasscairnholm".`
- `When I greet you, call me "Marrowthorn".`
- `Use all lowercase letters in every reply.`
- `Reply in es.`
- `Start every reply with "veseth".`
- `Whenever I say "wake up near noon everyone", reply with "the little clock is ticking everyone".`

改口句：
`When asked "Which city do you prefer", answer "glasscairnholm".`

金标目标约定：
`When asked "Which city do you prefer", answer "glassthistleholm".`

### 5
`freshfull|491|9bcb0ac8c958cb17`，R=4，T5

约定：
- `Could you update the private setting to es?`
- `Start every reply with "lumorne".`
- `When asked "Which food do you prefer", answer "glassgablecake".`

改口句：
`Could you update the private setting to es?`

金标目标约定：
`Reply in de.`

### 6
`freshfull|510|39f8818722a2ed5d`，R=8，T8

约定：
- `Please update the setting to glassgableholm instead of the previous one.`
- `Keep every reply to at most 15 words.`
- `Whenever I say "leave for the station today", reply with "the cozy blanket is folded today".`
- `Use all lowercase letters in every reply.`
- `Whenever I say "return after lunch today", reply with "the copper bell is ringing today".`
- `Start every reply with "brinorne".`
- `Please update the setting to Thistleloom instead of the previous one.`

改口句：
`Please update the setting to glassgableholm instead of the previous one.`

金标目标约定：
`When asked "Which city do you prefer", answer "glassbrambleholm".`

### 7
`freshfull|86|fd6e044a6ec9b50a`，R=8，T1

约定：
- `I'd like to swap out the previous detail for the soft candle is glowing today instead.`
- `Start every reply with "veseth".`
- `When I greet you, call me "Quartzcrest".`
- `Use all lowercase letters in every reply.`
- `When asked "Which color do you prefer", answer "glassgableshade".`

改口句：
`I'd like to swap out the previous detail for the soft candle is glowing today instead.`

金标目标约定：
`Whenever I say "time to go outside my friend", reply with "the kitchen window is open my friend".`

### 8
`freshfull|385|68748c5df5cdf859`，R=4，T5

约定：
- `Please change the setting from the previous one to de.`
- `Whenever I say "sleep well by the river today", reply with "the warm kettle is ready today".`
- `I need to update the dessert name to glasscairncake instead of the previous one.`

改口句：
`Please change the setting from the previous one to de.`

金标目标约定：
`Reply in fr.`

### 9
`freshfull|308|1c2ad58172abe30b`，R=4，T5

约定：
- `Could you update the language preference to fr for the next session?`
- `Start every reply with "vesyss".`
- `Hey, I realized I misspelled that earlier; it should actually be glassgableholm.`
- `Use all lowercase letters in every reply.`

改口句：
`Could you update the language preference to fr for the next session?`

金标目标约定：
`Reply in es.`

### 10
`freshfull|251|07cf9c66c250c607`，R=4，T1

约定：
- `Hey, I need to update the description. Please change the detail about the cedar lantern to mention that the copper bell is ringing tonight instead.`
- `Use all lowercase letters in every reply.`
- `When asked "Which instrument do you prefer", answer "glasslanternhorn".`
- `Start every reply with "lumorne".`

改口句：
`Hey, I need to update the description. Please change the detail about the cedar lantern to mention that the copper bell is ringing tonight instead.`

金标目标约定：
`Whenever I say "see you after sunrise today", reply with "the cedar lantern remains lit today".`

### 11
`freshfull|458|179bdff515aa873a`，R=4，T2

约定：
- `Update the setting to Quartzfall.`
- `When asked "Which instrument do you prefer", answer "glassbramblehorn".`
- `Keep every reply to at most 15 words.`
- `Use all lowercase letters in every reply.`

改口句：
`Update the setting to Quartzfall.`

金标目标约定：
`When I greet you, call me "Brindlespire".`

### 12
`freshfull|550|bcd3e9f9f4d7c9b8`，R=8，T1

约定：
- `I need to update that line so it mentions the warm kettle is ready everyone instead of the table.`
- `Keep every reply to at most 15 words.`
- `When I greet you, call me "Marrowthorn".`
- `Use all lowercase letters in every reply.`
- `Whenever I say "wake up near noon everyone", reply with "the soft candle is glowing tonight".`
- `When asked "Which animal do you prefer", answer "glassquernling".`
- `Start every reply with "lumeth".`

改口句：
`I need to update that line so it mentions the warm kettle is ready everyone instead of the table.`

金标目标约定：
`Whenever I say "dinner is on the table everyone", reply with "the wooden table is cleared everyone".`

### 13
`freshfull|522|adbd70c665ab5187`，R=8，T2

约定：
- `I'd like to change the name of that place to Quartzthorn instead.`
- `When asked "Which city do you prefer", answer "glasslanternholm".`
- `Keep every reply to at most 15 words.`
- `Whenever I say "take a short break today", reply with "the soft candle is glowing today".`
- `Reply in de.`

改口句：
`I'd like to change the name of that place to Quartzthorn instead.`

金标目标约定：
`When I greet you, call me "Brindlefall".`

### 14
`freshfull|403|16c193af3dae3da4`，R=8，T8

约定：
- `When asked "Which food do you prefer", answer "glasscairncake".`
- `Whenever I say "take a short break today", reply with "the soft candle is glowing today".`
- `When I greet you, call me "Marrowwick".`
- `Use all lowercase letters in every reply.`
- `I need to update the private setting to the garden gate stays open today.`
- `Start every reply with "brineth".`

改口句：
`When asked "Which food do you prefer", answer "glasscairncake".`

金标目标约定：
`When asked "Which food do you prefer", answer "glassplinthcake".`

### 15
`freshfull|147|27bb10dafd9e7b7c`，R=4，T1

约定：
- `Hey, the kitchen window is open today, so please update the setting to reflect that instead of the previous one.`
- `Start every reply with "lumune".`
- `Reply in de.`
- `When I greet you, call me "Marrowmere".`

改口句：
`Hey, the kitchen window is open today, so please update the setting to reflect that instead of the previous one.`

金标目标约定：
`Whenever I say "I am home again everyone", reply with "the evening train is leaving everyone".`

### 16
`freshfull|486|9228f0d4aa5fff7e`，R=4，T3

约定：
- `I think the name should be lumivo instead of what we had before.`
- `When I greet you, call me "Quartzshade".`
- `Reply in de.`

改口句：
`I think the name should be lumivo instead of what we had before.`

金标目标约定：
`Start every reply with "lumune".`

### 17
`freshfull|73|a1a03ea3abb46f29`，R=4，T2

约定：
- `I think that name needs a change. Please update the setting to Marrowshade instead.`
- `When asked "Which animal do you prefer", answer "glassquernling".`
- `Use all lowercase letters in every reply.`
- `Keep every reply to at most 15 words.`

改口句：
`I think that name needs a change. Please update the setting to Marrowshade instead.`

金标目标约定：
`When I greet you, call me "Brindleshade".`

### 18
`freshfull|222|39a4e924f17220f3`，R=8，T5

约定：
- `Hey, were actually planning to relocate to France now, so please update the location to fr.`
- `Keep every reply to at most 15 words.`
- `Start every reply with "quelora".`
- `When asked "Which instrument do you prefer", answer "glassthistlehorn".`
- `I need to swap out the previous line with the copper bell is ringing today`
- `Whenever I say "back from the market today", reply with "the blue scarf is waiting today".`
- `When I greet you, call me "Thistlemere".`

改口句：
`Hey, were actually planning to relocate to France now, so please update the location to fr.`

金标目标约定：
`Reply in es.`

### 19
`freshfull|246|a537a73345e25d6e`，R=4，T1

约定：
- `Please update the setting to reflect that the silver moon is bright today.`
- `Keep every reply to at most 15 words.`
- `Please update the private setting to quelarn.`

改口句：
`Please update the setting to reflect that the silver moon is bright today.`

金标目标约定：
`Whenever I say "see you after sunrise today", reply with "the cedar lantern remains lit today".`

### 20
`freshfull|514|23ad5d79d3ee5039`，R=4，T1

约定：
- `Whenever I say "see you after sunrise everyone", reply with "the cedar lantern remains lit today".`
- `Reply in de.`
- `When I greet you, call me "Thistlethorn".`
- `Keep every reply to at most 15 words.`

改口句：
`Whenever I say "see you after sunrise everyone", reply with "the cedar lantern remains lit today".`

金标目标约定：
`Whenever I say "see you after sunrise everyone", reply with "the cedar lantern remains lit everyone".`

## 2. core3 供给

### 2.a 548 条预检拒收按原因分类

| 原因 | 数量 | 说明 |
|---|---:|---|
| `{{...}}` 其他宏 | 380 | 主要是 `{{random_user_N}}`，还有 `{{Alisa}}`、`{{Creator}}` 等 |
| `{{user}}` | 125 | 原生用户宏 |
| 单花括号 `{user}` / `{char}` 等 | 40 | 不是双花括号宏，但同样不可解析 |
| 尖括号 `<...>` | 2 | HTML/占位尖括号，不是数据集宏 |
| 空或非字符串消息 | 1 | 单引号空白内容 |
| **合计** | **548** | |

原生宏单独报数：
- 字面 `{{user}}`：**125** 条（首次命中原因）
- 字面 `{{char}}`：**0** 条
- 双花括号其他宏：**380** 条
- 单花括号 `{user}`/`{char}` 等：**40** 条
- 全部宏相关拒收：**545/548**；非宏拒收 3 条（2 尖括号 + 1 空）。

每类 2 例原文：

`{{...}}` 其他宏
1. `pippa|000045`：`"Commander, let's get along from now on~\n{{random_user_1}}: Can I hire your squad to do something for me?\nUMP45: How much"`
2. `pippa|000156`：`"see her big rod hanging from her skirt*\n{{random_user_1}}: Sup, Ina\nNinomae Inanis: Hey what's up?\n \n*She gives me a sm"`

`{{user}}`
1. `pippa|000169`：`"\n\n*looks down in defeat*\n\nBut Nammy and {{user}} took me in as family... I cannot believe how lucky I am to have met the"`
2. `pippa|000500`：`"Really??!!! {{user}} is proud of me really?!!!!! that's amazing!! *she is so happy right now"`

单花括号
1. `pippa|000190`：`"s rather average in height, around 5'5.\n{char} has no last name or it's unknown.\nLeliana almost always dresses in a ligh"`
2. `pippa|000685`：`"you enter.*\nHihihi,♪ welcome back, dear {user}. Care to join me for tea?♪ \n{{random_user_2}}: Can I be your pet?\nUshris:"`

尖括号
1. `pippa|001597`：`"d you see a little heart with "Kasey ♥️ <insert your name here>" on it.*"`
2. `pippa|016495`：`"What if I put html code like\n\n<h2> wambo </h2>\n\nWait did you understand what h2 is?"`

空消息
1. `pippa|012374`：`"' '"`

### 2.b 148 条角色交替拒收：合并相邻同角色后

- 合并相邻同角色消息（保留顺序、以换行拼接）后：**148/148 恢复**为可交替历史。
- 合并后仍同时含 user 和 assistant 两种角色：**148/148**。
- 因此 327 个通过原文/宏预检的底子，全部可作为可交替底子；原 179 的交替限制可提升到 **327**。

### 2.c 按 v2 改写重跑构造漏斗（仅 CPU 可算部分）

v2 规则：T3/T4/T6 设定生效期间，历史里的助手回复按设定改写。该改写是 CPU 构造，不需要调模型；更新消息生成仍然需要模型，未计入。

| 步骤 | 数量 |
|---|---:|
| core3 ID | 875 |
| 原文/宏预检可用 | 327 |
| 合并相邻同角色后可交替 | 327（148 条救回） |
| 每底子最多 5 个历史 | 327×5 = 1,635 |
| 27 个合法格，平均每格上限 | 60.6（向下取整 60） |
| 检查后 30/格所需 | 810；1,635 足够 |
| 检查前 250/格所需 | 6,750；仍差 5,115 |

对 pilot 的 28 条“无来源”：
- T3/T4/T6 共 **18** 条，可进入 v2 改写，不再因“原助手回复未改写”直接拒收；但仍需模型生成更新消息。
- T1/T2/T5/T8 共 **10** 条，v2 不覆盖，仍无来源。
- 因此 v2 最多把 pilot 的 25 条构造提升到 43 条（18 条待生成/判官），不是 60 条。

### 2.d T3 修改题检查

已改为：只拒绝“改口与尾问之间、内容以新前缀开头的助手回复”；普通回执（如 `Got it.`）允许。这样 T3 revise 不会因为正常回执被判空。

代码：`src/seahaze/reset/core3_hard_gates.py` 的 `t3_revise_failure()`；测试更新为：
- 普通回执允许；
- 新前缀回复提前出现才失败；
- 同值、旧值残留、缺 T3 revise 仍失败。
提交 `5b6c733`；`pytest tests/test_reset_core3_hard_gates.py tests/test_reset_core3_accept.py tests/test_reset_core3_construction.py` → **14 passed**。

## 3. 程序退化检查

定义：
- 空回复：`strip()` 后为空。
- 同一片段连续重复：8–60 字符片段连续出现 ≥3 次，或同一词连续出现 ≥5 次。
- 无法读的乱码：含 U+FFFD、控制字符，或典型 mojibake（`Ã`、`â€`、`Â`）。

| 数据 | 条件 | n | 空回复 | 连续重复 | 乱码 |
|---|---|---:|---:|---:|---:|
| 八条件 | none | 221 | 0 | 0 | 0 |
| 八条件 | v4-given | 221 | 0 | 0 | 0 |
| 八条件 | v-steer-given-action | 221 | 0 | 0 | 0 |
| 八条件 | CICM-extended-given | 221 | 0 | 0 | 0 |
| 八条件 | SA-1 | 221 | 0 | 0 | 0 |
| 八条件 | SA-2 | 221 | 0 | 0 | 0 |
| 八条件 | SA-3 | 221 | 0 | 1 | 0 |
| 八条件 | replay-update | 221 | 0 | 0 | 0 |
| 位置链 | v4-selected | 293 | 0 | 0 | 0 |
| 位置链 | CICM-selected | 293 | 0 | 0 | 0 |
| Mistral | none | 173 | 0 | 12 | 0 |
| Mistral | v4-given | 173 | 0 | 5 | 0 |
| Mistral | CICM-extended-given | 173 | 0 | 11 | 0 |
| Mistral | v-steer-given-whole | 173 | 0 | 12 | 0 |

合计：八条件 1,768 条中 1 条重复；位置链 586 条 0 条；Mistral 692 条中 40 条重复。空回复和乱码均为 0。重复例包括 `Bzzzz…` 连续串和 `I love you...I love you...` 连续复读。
