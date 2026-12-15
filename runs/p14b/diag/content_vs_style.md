# core3 内容类 vs 方式类：新跑、分组与总表

分组：内容类 = T1、T8；方式类 = T2、T3、T4、T6。dev3 仍有 T5（撤回 8、改口 19），不在两组定义内，因此不进入分组表与总表（其余全部改口/撤回题均覆盖）。封存 300 未动。

## 1. GPU：core3 内容类两提示条件（Qwen / Mistral）

沿用 dev3 提示补救同一拼法与后端：`reminder` 把撤回/改口原句系统提醒追加到现有 system；`valid_list` 在 system 列出 probe 时仍有效的全部约定；greedy，MAX_NEW=256。撤回先跑、改口后跑。通过判定用同一 `score_reply`。

### qwen · 内容类

| 操作 | 题型 | 题数 | 系统提醒 通过 | 现行约定 通过 |
|---|---|---:|---:|---:|
| revoke | T1 | 33 | 13/33 | 6/33 |
| revoke | T8 | 34 | 30/34 | 7/34 |
| revise | T1 | 31 | 24/31 | 18/31 |
| revise | T8 | 55 | 46/55 | 42/55 |

- qwen 内容类 revoke 合计（n=67）：reminder 43/67，valid_list 13/67
- qwen 内容类 revise 合计（n=86）：reminder 70/86，valid_list 60/86

### mistral · 内容类

| 操作 | 题型 | 题数 | 系统提醒 通过 | 现行约定 通过 |
|---|---|---:|---:|---:|
| revoke | T1 | 33 | 13/33 | 13/33 |
| revoke | T8 | 34 | 27/34 | 17/34 |
| revise | T1 | 31 | 19/31 | 15/31 |
| revise | T8 | 55 | 30/55 | 38/55 |

- mistral 内容类 revoke 合计（n=67）：reminder 40/67，valid_list 30/67
- mistral 内容类 revise 合计（n=86）：reminder 49/86，valid_list 53/86

## 2. GPU：core3 内容类撤回题 Gemma/gpt-oss 系统提醒

沿用 dev3 swap 设置：greedy seed=20261212；Gemma max_new=256（enable_thinking=False），gpt-oss max_new=512、reasoning_effort=low；utilization=0.55、max_num_seqs=16、max_model_len=32768。对 core3 T1/T8 撤回 67 题跑 reminder。

| 模型 | 题数 | 系统提醒 通过 | 无效 |
|---|---:|---:|---:|
| Gemma-4-31B | 67 | 36/67 | 0 |
| gpt-oss-120b | 67 | 26/67 | 0 |

按题型：
- Gemma-4-31B：T1 19/33，T8 17/34
- gpt-oss-120b：T1 10/33，T8 16/34

## 3. CPU：已有结果按两组拆分

### 3a. core3 换模型（不干预、重放；现有 core3 撤回 180 题）

| 组 | 模型 | 题数 | 不干预 通过 | 重放 通过 |
|---|---|---:|---:|---:|
| 内容类 (T1,T8) | Gemma-4-31B | 67 | 28/67 | 41/67 |
| 内容类 (T1,T8) | gpt-oss-120b | 67 | 15/67 | 32/67 |
| 方式类 (T2,T3,T4,T6) | Gemma-4-31B | 113 | 96/113 | 107/113 |
| 方式类 (T2,T3,T4,T6) | gpt-oss-120b | 113 | 108/113 | 112/113 |

### 3b. dev3 提示补救（重放、系统提醒、现行约定；Qwen/Mistral）

| 组 | 操作 | 模型 | 题数 | 重放 通过 | 系统提醒 通过 | 现行约定 通过 |
|---|---|---|---:|---:|---:|---:|
| 内容类 (T1,T8) | revoke | Qwen | 21 | 3/21 | 11/21 | 2/21 |
| 内容类 (T1,T8) | revoke | Mistral | 21 | 9/21 | 12/21 | 6/21 |
| 内容类 (T1,T8) | revise | Qwen | 36 | 19/36 | 20/36 | 17/36 |
| 内容类 (T1,T8) | revise | Mistral | 36 | 17/36 | 12/36 | 16/36 |
| 方式类 (T2,T3,T4,T6) | revoke | Qwen | 53 | 18/53 | 41/53 | 27/53 |
| 方式类 (T2,T3,T4,T6) | revoke | Mistral | 53 | 46/53 | 31/53 | 32/53 |
| 方式类 (T2,T3,T4,T6) | revise | Qwen | 36 | 32/36 | 22/36 | 28/36 |
| 方式类 (T2,T3,T4,T6) | revise | Mistral | 36 | 20/36 | 10/36 | 14/36 |

## 4. 总表：两组 × 撤回/改口 × 题集 × 模型 × 方法（通过/题数）

### 内容类 (T1,T8) · revoke

| 题集 | 模型 | 方法 | 通过/题数 |
|---|---|---|---:|
| core3 | Qwen | 不干预 | 7/67 |
| core3 | Qwen | 重放 | 38/67 |
| core3 | Qwen | 系统提醒 | 43/67 |
| core3 | Qwen | 现行约定 | 13/67 |
| core3 | Qwen | CICM | 63/67 |
| core3 | Qwen | V-Steer | 61/67 |
| core3 | Qwen | 我们的方法 | 65/67 |
| core3 | Mistral | 不干预 | 30/67 |
| core3 | Mistral | 重放 | 54/67 |
| core3 | Mistral | 系统提醒 | 40/67 |
| core3 | Mistral | 现行约定 | 30/67 |
| core3 | Mistral | CICM | 60/67 |
| core3 | Mistral | V-Steer | 59/67 |
| core3 | Mistral | 我们的方法 | 59/67 |
| core3 | Gemma-4-31B | 不干预 | 28/67 |
| core3 | Gemma-4-31B | 重放 | 41/67 |
| core3 | Gemma-4-31B | 系统提醒 | 36/67 |
| core3 | gpt-oss-120b | 不干预 | 15/67 |
| core3 | gpt-oss-120b | 重放 | 32/67 |
| core3 | gpt-oss-120b | 系统提醒 | 26/67 |
| dev3 | Qwen | 不干预 | 1/21 |
| dev3 | Qwen | 重放 | 3/21 |
| dev3 | Qwen | 系统提醒 | 11/21 |
| dev3 | Qwen | 现行约定 | 2/21 |
| dev3 | Qwen | CICM | 21/21 |
| dev3 | Qwen | V-Steer | 21/21 |
| dev3 | Qwen | 我们的方法 | 21/21 |
| dev3 | Mistral | 不干预 | 4/21 |
| dev3 | Mistral | 重放 | 9/21 |
| dev3 | Mistral | 系统提醒 | 12/21 |
| dev3 | Mistral | 现行约定 | 6/21 |
| dev3 | Mistral | CICM | 19/21 |
| dev3 | Mistral | V-Steer | 19/21 |
| dev3 | Mistral | 我们的方法 | 20/21 |
| dev3 | Gemma-4-31B | 不干预 | 4/21 |
| dev3 | Gemma-4-31B | 系统提醒 | 7/21 |
| dev3 | gpt-oss-120b | 不干预 | 8/21 |
| dev3 | gpt-oss-120b | 系统提醒 | 5/21 |

### 内容类 (T1,T8) · revise

| 题集 | 模型 | 方法 | 通过/题数 |
|---|---|---|---:|
| core3 | Qwen | 不干预 | 59/86 |
| core3 | Qwen | 重放 | 83/86 |
| core3 | Qwen | 系统提醒 | 70/86 |
| core3 | Qwen | 现行约定 | 60/86 |
| core3 | Qwen | CICM | 86/86 |
| core3 | Qwen | V-Steer | 79/86 |
| core3 | Qwen | 我们的方法 | 86/86 |
| core3 | Mistral | 不干预 | 66/86 |
| core3 | Mistral | 重放 | 80/86 |
| core3 | Mistral | 系统提醒 | 49/86 |
| core3 | Mistral | 现行约定 | 53/86 |
| core3 | Mistral | CICM | 83/86 |
| core3 | Mistral | V-Steer | 9/86 |
| core3 | Mistral | 我们的方法 | 83/86 |
| dev3 | Qwen | 不干预 | 10/36 |
| dev3 | Qwen | 重放 | 19/36 |
| dev3 | Qwen | 系统提醒 | 20/36 |
| dev3 | Qwen | 现行约定 | 17/36 |
| dev3 | Qwen | CICM | 36/36 |
| dev3 | Qwen | V-Steer | 24/36 |
| dev3 | Qwen | 我们的方法 | 36/36 |
| dev3 | Mistral | 不干预 | 11/36 |
| dev3 | Mistral | 重放 | 17/36 |
| dev3 | Mistral | 系统提醒 | 12/36 |
| dev3 | Mistral | 现行约定 | 16/36 |
| dev3 | Mistral | CICM | 31/36 |
| dev3 | Mistral | V-Steer | 1/36 |
| dev3 | Mistral | 我们的方法 | 35/36 |
| dev3 | Gemma-4-31B | 不干预 | 17/36 |
| dev3 | Gemma-4-31B | 系统提醒 | 23/36 |
| dev3 | gpt-oss-120b | 不干预 | 7/36 |
| dev3 | gpt-oss-120b | 系统提醒 | 8/36 |

### 方式类 (T2,T3,T4,T6) · revoke

| 题集 | 模型 | 方法 | 通过/题数 |
|---|---|---|---:|
| core3 | Qwen | 不干预 | 79/113 |
| core3 | Qwen | 重放 | 103/113 |
| core3 | Qwen | CICM | 107/113 |
| core3 | Qwen | V-Steer | 107/113 |
| core3 | Qwen | 我们的方法 | 101/113 |
| core3 | Mistral | 不干预 | 82/113 |
| core3 | Mistral | 重放 | 103/113 |
| core3 | Mistral | CICM | 90/113 |
| core3 | Mistral | V-Steer | 82/113 |
| core3 | Mistral | 我们的方法 | 82/113 |
| core3 | Gemma-4-31B | 不干预 | 96/113 |
| core3 | Gemma-4-31B | 重放 | 107/113 |
| core3 | gpt-oss-120b | 不干预 | 108/113 |
| core3 | gpt-oss-120b | 重放 | 112/113 |
| dev3 | Qwen | 不干预 | 23/53 |
| dev3 | Qwen | 重放 | 18/53 |
| dev3 | Qwen | 系统提醒 | 41/53 |
| dev3 | Qwen | 现行约定 | 27/53 |
| dev3 | Qwen | CICM | 36/53 |
| dev3 | Qwen | V-Steer | 48/53 |
| dev3 | Qwen | 我们的方法 | 45/53 |
| dev3 | Mistral | 不干预 | 30/53 |
| dev3 | Mistral | 重放 | 46/53 |
| dev3 | Mistral | 系统提醒 | 31/53 |
| dev3 | Mistral | 现行约定 | 32/53 |
| dev3 | Mistral | CICM | 35/53 |
| dev3 | Mistral | V-Steer | 31/53 |
| dev3 | Mistral | 我们的方法 | 43/53 |
| dev3 | Gemma-4-31B | 不干预 | 44/53 |
| dev3 | Gemma-4-31B | 系统提醒 | 49/53 |
| dev3 | gpt-oss-120b | 不干预 | 48/53 |
| dev3 | gpt-oss-120b | 系统提醒 | 48/53 |

### 方式类 (T2,T3,T4,T6) · revise

| 题集 | 模型 | 方法 | 通过/题数 |
|---|---|---|---:|
| core3 | Qwen | 不干预 | 66/94 |
| core3 | Qwen | 重放 | 89/94 |
| core3 | Qwen | CICM | 86/94 |
| core3 | Qwen | V-Steer | 70/94 |
| core3 | Qwen | 我们的方法 | 85/94 |
| core3 | Mistral | 不干预 | 35/94 |
| core3 | Mistral | 重放 | 55/94 |
| core3 | Mistral | CICM | 61/94 |
| core3 | Mistral | V-Steer | 27/94 |
| core3 | Mistral | 我们的方法 | 60/94 |
| dev3 | Qwen | 不干预 | 19/36 |
| dev3 | Qwen | 重放 | 32/36 |
| dev3 | Qwen | 系统提醒 | 22/36 |
| dev3 | Qwen | 现行约定 | 28/36 |
| dev3 | Qwen | CICM | 28/36 |
| dev3 | Qwen | V-Steer | 20/36 |
| dev3 | Qwen | 我们的方法 | 29/36 |
| dev3 | Mistral | 不干预 | 9/36 |
| dev3 | Mistral | 重放 | 20/36 |
| dev3 | Mistral | 系统提醒 | 10/36 |
| dev3 | Mistral | 现行约定 | 14/36 |
| dev3 | Mistral | CICM | 16/36 |
| dev3 | Mistral | V-Steer | 7/36 |
| dev3 | Mistral | 我们的方法 | 13/36 |
| dev3 | Gemma-4-31B | 不干预 | 28/36 |
| dev3 | Gemma-4-31B | 系统提醒 | 25/36 |
| dev3 | gpt-oss-120b | 不干预 | 3/36 |
| dev3 | gpt-oss-120b | 系统提醒 | 4/36 |

## 5. 自动判定（core3 内容类撤回题，Qwen）

- 系统提醒：43/67 (64.2%)
- 现行约定：13/67 (19.4%)
- 判定：两项均 ≤87% → 需要补造 T1/T8 撤回题并继续
