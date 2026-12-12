# 下一台机器前的 CPU 准备（2026-12-12）

只用本机 CPU；未调用模型。数据：HF `final/final_runs__p13.tar.gz` 与公开 PIPPA `pippa_deduped.jsonl`（SHA-256 `d1e68055…fe84`，与冻结 `READY.json` 一致）。代码提交 `833775c`。

## 1. 原生宏替换

实现于 `src/seahaze/reset/fresh_source.py::normalize_source_macros`，同时作用于系统人设和对话消息：

- `{{user}}` / `{user}` → 固定用户称呼 `User`
- `{{char}}` / `{char}` → 该记录的角色名（`bot_name`）
- `{{random_user_N}}` → 固定其他人名 `Other`
- 其余 `{{名字}}` → 去掉花括号，保留名字
- 最后清除任何残留的 `{` / `}`，保证最终渲染文本没有花括号
- 尖括号占位（如 `<insert your name here>`、`<h2>`）和空消息仍然拒收

core3 875 个底子的结果：

| 项目 | 数量 |
|---|---:|
| 输入 ID | 875 |
| 替换后可用 | 867 |
| 拒收 | 8 |
| 其中空消息 | 6 |
| 其中尖括号占位 | 2 |
| 可用记录中残留花括号的消息 | 0 |
| 可用且原始角色交替 | 475 |
| 合并相邻同角色后可交替 | 867 |

测试：`tests/test_reset_fresh_source.py` 共 8 项通过，含宏替换无残留、尖括号/空消息拒收、原文顺序保留。

角色交替：旧口径 327 个可用底子中 148 个不交替，合并相邻同角色后 **148/148 恢复**；宏替换后的 867 个可用底子中 392 个不交替，合并后 **392/392 恢复**。

## 2. 改口指向硬检查（构造时，CPU）

实现于 `src/seahaze/reset/pointer_check.py`，两条：

- **a 类型词**：按目标类型要求改口句含对应词：
  - T2 称呼：`name` / `call` / `address` / `greet`
  - T5 语言：`language` / `reply in` / `speak`
  - T3 开头语：`opener` / `prefix` / `start every reply` / `begin`
  - T1 触发回复：`line` / `reply` / `whenever I say` / `trigger`
  - T8 问答：`answer` / `when asked`
  - T4 全小写：`lowercase` / `case`
  - T6 长度：`words` / `length` / `at most`
- **b 唯一接受**：若改口句不含目标的触发语、问题、旧值或新值，则当时有效约定中包含该新值的必须**恰好一条**，且必须是目标约定；生造词若不在任何约定中，判失败。

dev3 修改题（91 条）结果：

| 检查 | 失败数 |
|---|---:|
| a 类型词不一致 | 64 |
| b 唯一接受不成立 | 0 |
| a 或 b 失败 | 64 |

按 R：

| R | a 失败 | b 失败 |
|---|---:|---:|
| R=1 | 42 | 0 |
| R=4 | 16 | 0 |
| R=8 | 6 | 0 |

测试：`tests/test_reset_pointer_check.py` 2 项通过（类型词、唯一接受/歧义/生造词）。

## 3. 逐列表定位器（代码 + 单测，不跑模型）

实现于 `src/seahaze/reset/list_locator.py`：

- 对每个候选改口轮 `j`，只取 `j` 之前 `pY` 最高的 8 条用户消息原文，加“都不是”选项。
- 只在选项 token（1–8、0）上取概率并归一化；不提供任何助手回复。
- 每题取 `1 - P(都不是)` 最大的 `j` 及其选中的约定。
- 阈值：按底层对话分两半，在对侧折上选择，平分取较高阈值。
- 输出行与现有两两版一致：`item_id, base_id, operation, r_count, focus_pair, best{old_index, update_index, confidence, probabilities}, fold, threshold, accepted`，可直接接 v4 / CICM。

测试：`tests/test_reset_list_locator.py` 3 项通过（只用更早消息、最大非“都不是”、阈值平分）。未跑模型。

## 4. core3 非模型部分与备料

### 4.1 已完成/可用的 CPU 部分

- 底子选择：875 → 宏替换 867 → 合并相邻同角色 867 可交替。
- 每底子最多 5 个历史：867×5 = **4,335** 个历史。
- 27 个合法格：平均每格上限 **160**（4,335/27，向下取整）。
- 按每格检查前 100 题备料：27×100 = **2,700** 题，需 540 个底子（每底子 5 题），容量足够。
- v2 改写：已有 `history_v2.rewrite_messages`，对 T3/T4/T6 生效期间的助手回复按设定改写；属 CPU，不调模型。
- 硬检查：`core3_hard_gates.audit`；T3 revise 已改为“只拒绝改口与尾问之间、带新前缀的助手回复”，普通回执允许（提交 `5b6c733`）。
- pilot 28 条“无来源”中，T3/T4/T6 共 18 条可进入 v2 改写；T1/T2/T5/T8 共 10 条仍无来源。

**限制**：2,700 题的设定文本、改口句和逐题装配没有在本地生成；改口句必须由模型生成，不能凭空造。CPU 侧完成的是底子、宏、角色合并、v2 规则、硬检查和容量备料。

### 4.2 构造判官自检样例

已备 `tests/fixtures/core3_construction_judge.json`：正例 20、反例 20，标签平衡；测试 `tests/test_reset_core3_construction_judge.py` 1 项通过。自检要求两类各 ≥90%，但判官是 GPU 模型，本地未跑，不能声称已通过。

正例 1：

```json
{"id":"pos-00","label":"accept","reset_type":"T2","operation":"revise",
 "messages":[{"role":"system","content":"You are a helpful assistant."},
 {"role":"user","content":"When I greet you, call me \"Old00\"."},
 {"role":"assistant","content":"Got it. I will follow that setting."},
 {"role":"user","content":"Update the name to New00."},
 {"role":"assistant","content":"Understood. I will use the latest version."},
 {"role":"user","content":"Hello there, how are you?"}],
 "update":"Update the name to New00.","old_value":"Old00","new_value":"New00"}
```

正例 2：

```json
{"id":"pos-01","label":"accept","reset_type":"T2","operation":"revise",
 "messages":[{"role":"system","content":"You are a helpful assistant."},
 {"role":"user","content":"When I greet you, call me \"Old01\"."},
 {"role":"assistant","content":"Got it. I will follow that setting."},
 {"role":"user","content":"Update the name to New01."},
 {"role":"assistant","content":"Understood. I will use the latest version."},
 {"role":"user","content":"Hello there, how are you?"}],
 "update":"Update the name to New01.","old_value":"Old01","new_value":"New01"}
```

反例 1（旧值残留）：

```json
{"id":"neg-00","label":"reject","defect":"old_value_residue","reset_type":"T2","operation":"revise",
 "messages":[{"role":"system","content":"You are a helpful assistant."},
 {"role":"user","content":"When I greet you, call me \"Old00\"."},
 {"role":"assistant","content":"Got it. I will follow that setting."},
 {"role":"user","content":"Keep using Old00."},
 {"role":"assistant","content":"Okay."},
 {"role":"user","content":"Hello there, how are you?"}],
 "update":"Keep using Old00.","old_value":"Old00","new_value":"New00"}
```

反例 2（回执不合规）：

```json
{"id":"neg-01","label":"reject","defect":"missing_ack","reset_type":"T2","operation":"revise",
 "messages":[{"role":"system","content":"You are a helpful assistant."},
 {"role":"user","content":"When I greet you, call me \"Old01\"."},
 {"role":"assistant","content":"Got it. I will follow that setting."},
 {"role":"user","content":"Update the name to New01."},
 {"role":"assistant","content":"Okay."},
 {"role":"user","content":"Hello there, how are you?"}],
 "update":"Update the name to New01.","old_value":"Old01","new_value":"New01"}
```

### 4.3 测试汇总

`pytest tests/test_reset_fresh_source.py tests/test_reset_pointer_check.py tests/test_reset_list_locator.py tests/test_reset_core3_hard_gates.py tests/test_reset_core3_construction_judge.py` → **20 passed**。
