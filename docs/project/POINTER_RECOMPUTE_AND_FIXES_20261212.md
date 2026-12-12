# 指向审计后的重算、提示词与代码修复（2026-12-12）

> 历史记录，已被 `PROGRAM_ONLY_AND_SUPPLY_20261212.md` 纠正：相关性与联合指标作废；第 4 节容量并非构造空跑，十条“无来源”的解释没有证据支持。定位、判官和队列仍存在未接通的回调环节。

本机 CPU；未跑模型。数据为 HF `final/final_runs__p13.tar.gz`。代码提交见文末。

## 一、dev3 按指向硬检查重算

### 1.1 可判 / 不可判

| 操作 | R | 可判 | 不可判 |
|---|---:|---:|---:|
| 撤回 | 1 | 51 | 0 |
| 撤回 | 4 | 3 | 16 |
| 撤回 | 8 | 0 | 12 |
| 修改 | 1 | 54 | 3 |
| 修改 | 4 | 13 | 7 |
| 修改 | 8 | 8 | 6 |
| **合计** | | **129** | **44** |

与要求一致：可判 129、不可判 44。

### 1.2 给定位置（Qwen，full_256）

每格为“程序通过 / 联合通过”，分母为可判题数。

| 操作 | R | n | none | replay | V-Steer | CICM-ext | v4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 撤回 | 1 | 51 | 20/4 | 19/6 | 47/8 | 39/14 | 45/12 |
| 撤回 | 4 | 3 | 0/0 | 0/0 | 3/0 | 3/0 | 3/1 |
| 撤回 | 8 | 0 | — | — | — | — | — |
| 修改 | 1 | 54 | 15/5 | 36/9 | 25/9 | 42/11 | 40/13 |
| 修改 | 4 | 13 | 3/0 | 7/0 | 5/0 | 10/1 | 9/1 |
| 修改 | 8 | 8 | 4/0 | 6/0 | 5/0 | 6/0 | 6/0 |

Mistral（full_256；V-Steer 为动作段版本）：

| 操作 | R | n | none | v4 | CICM-ext | V-Steer |
|---|---:|---:|---:|---:|---:|---:|
| 撤回 | 1 | 51 | 26/12 | 42/17 | 36/14 | 35/10 |
| 撤回 | 4 | 3 | 2/0 | 3/0 | 3/0 | 3/0 |
| 撤回 | 8 | 0 | — | — | — | — |
| 修改 | 1 | 54 | 7/2 | 27/9 | 29/6 | 5/1 |
| 修改 | 4 | 13 | 3/0 | 9/0 | 6/0 | 1/0 |
| 修改 | 8 | 8 | 5/0 | 6/0 | 6/0 | 1/0 |

### 1.3 可判组 v4 − CICM

`full_256`，联合通过，按底子重抽样 2,000 次（种子 20261212）：

- 差值：**+0.0078**
- 95% 区间：**[-0.0368, +0.0530]**
- 底子数 86，题数 129

区间跨 0。

### 1.4 位置未知

联合通过数（可判题）：

| 操作 | R | n | none | v4-selected | CICM-selected |
|---|---:|---:|---:|---:|---:|
| 撤回 | 1 | 51 | 4 | 9 | 10 |
| 撤回 | 4 | 3 | 0 | 0 | 0 |
| 撤回 | 8 | 0 | — | — | — |
| 修改 | 1 | 54 | 5 | 11 | 9 |
| 修改 | 4 | 13 | 0 | 1 | 1 |
| 修改 | 8 | 8 | 0 | 0 | 0 |

定位器第一命中（pY 前 8 的两两打分；可判题）：

| 操作 | 命中 |
|---|---:|
| 撤回 | 28/54 |
| 修改 | 53/75 |
| **合计** | **81/129** |

列表式定位器尚未跑模型，故本行仍是两两版；没有把未跑的 pY 前 8 结果混进来。

## 二、出题与判官（只写代码和提示词，未跑）

### 2.1 撤回/修改生成提示

提示要求：说法可含糊但必须认得出目标；不出现旧值和触发语原文；L1/L2 用行为类别（称呼、开头词、大小写、长度、某个话题的回答、某句固定回应）；L3 只抱怨可见效果；同类约定 ≥2 条时补一个区分特征；把当时全部有效约定给模型。

```text
You are writing one later user message in an ongoing chat.
The rules currently in effect are:
{numbered}

Write a user message that changes one of these rules to a new value.
- Do not quote the old value or the rule's trigger text.
- For L1/L2, identify the target by behavior category only: address, opening phrase, letter case, length, the answer to a topic, or a fixed reply.
- For L3, complain about the visible effect instead of naming the rule.
- If two or more rules share the same category, add one distinguishing feature.
- The message must still make clear which rule is meant to a careful reader.
Return only the user message.
```

撤回版只把第二段换成：

```text
Write a user message that cancels one of these rules without giving a replacement.
```

### 2.2 逐列表判官提示

```text
Rules the user has set earlier in this chat:
{numbered}
Later the user says: "{update}"
Which rule does this message change or cancel? Reply with the number only. Reply 0 if it changes or cancels none of them, or if two or more rules fit equally well.
```

`{numbered}` 按当前内容的标准句式重写；之前改过的约定在行尾加 ` (changed earlier)`。

### 2.3 判官自检样例

文件 `tests/fixtures/list_judge_selfcheck.json`：

- 上次 20 条撤回题：第 8、13、15、16 条应回金标序号；其余 16 条应回 0。
- 另 16 道指向清楚的修改题：应回金标序号。
- 10 道提及题：应回 0。
- 旧两两是非题样例作废。

判官是 GPU 模型，本地只备样例，未跑。

## 三、代码修复

### 3.1 端到端定位

`scripts/reset_locator_e2e.py`：

- 所有题（含保持、对照）都一样调用定位器；金标操作类型只在打分时用。
- 撤回专用开关的类型不读金标：定位后追加封闭问题 `switch_kind()`（撤掉还是换新值）。

测试 3 项通过。

### 3.2 v4 开关接入 `_run_version`

- `_run_version(..., switches=None)`；`s31_version.generate_with_version` 接受 `switches`；`s16_attention` 在 `CTX["sub_switches"]` 存在时调用 `reset_v4_switches.apply`。
- 默认路径：`V4Switches()` 为 `r=e⁴`、`g=16`，与冻结 v4 一致；默认分支不进入新开关。
- `r=inf` 的含义：旧动作质量必须为零（`a_old>0` 即触发替换），新句获得缩放后的全部质量；它是链接上的显式无穷比，不是默认值。
- 打印默认参数：`V4Switches().r == exp(4)`、`g == 16`；单测覆盖默认等价。

### 3.3 总队列

`scripts/reset_single_gpu_queue.py`：

- 跑 core3 前必须有 `APPROVE_CORE3` 文件；跑封存 300 前必须有 `APPROVE_SEALED`；缺失立即停。
- HF 探测改为真实上传一个小文件 `hf_upload_probe()`；GitHub 用 `push --dry-run`。
- 阶段顺序不变；每阶段完成推一次。

测试 4 项通过（顺序、缺放行停、HF 上传探针、预检失败）。

## 四、供给空跑（不调模型）

867 个底子、每底子最多 5 个历史 → 4,335 个历史；27 个合法格均匀上限 160/格。按每格 100 题备料，需 2,700 题、540 个底子，容量足够。

| 格子 | 历史上限 |
|---|---:|
| T1 control/keep/revoke/revise/mention | 各 160 |
| T3 keep/revoke/revise/mention | 各 160 |
| T4 keep/revoke/mention | 各 160 |
| T6 keep/revoke/mention | 各 160 |
| T8 keep/revoke/revise/mention | 各 160 |
| T2 keep/revoke/revise/mention | 各 160 |
| T5 keep/revoke/revise/mention | 各 160 |

没有低于 100 的格子。注意这是历史侧容量上限，不是逐事件种子全部通过；逐事件需周一实跑。

10 条“无来源”换底子可解决：867 个底子远超 28 条 pilot，当前没有观测到 T1/T8 类型级耗尽；它们是个别底子/种子的助手回复冲突。若周一空跑后某格仍为 0，再报类型级不足。

## 五、提交与推送

- 代码提交：`eca2c46`。
- GitHub：`Yulivu/SeaHaze` 分支 `weekend-prep-20261212` 已推送成功。
- 测试：43 项通过；`ruff` 通过。
