# 最强提示压力测试（内容类撤回 150 = 原 67 + 新 83）

- 组合提示 = 重放撤回消息（`replay_messages(item, False)`）同时加系统提醒（含旧约定原句）。
- 不开思考：gpt-oss 沿用 `reasoning_effort=low`；全表不包含开思考条件。
- 通过数为同一 `score_reply` 的 gated 正确率；无效/截断照实记，不剔除。
- 复用已有 Qwen/Mistral/Gemma/gpt-oss 的不干预、重放、系统提醒行；其余为新跑。

## 通过数（正确/题数）

| 模型 | 题集 | 题数 | 不干预 | 重放 | 系统提醒 | 组合 |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen | old67 | 67 | 7/67 | 38/67 | 43/67 | 52/67 |
| qwen | new83 | 83 | 18/83 | 48/83 | 54/83 | 66/83 |
| mistral | old67 | 67 | 30/67 | 54/67 | 40/67 | 23/67 |
| mistral | new83 | 83 | 49/83 | 70/83 | 53/83 | 31/83 |
| gemma | old67 | 67 | 28/67 | 41/67 | 36/67 | 54/67 |
| gemma | new83 | 83 | 46/83 | 63/83 | 50/83 | 74/83 |
| gpt_oss | old67 | 67 | 15/67 | 32/67 | 26/67 | 39/67 |
| gpt_oss | new83 | 83 | 30/83 | 38/83 | 31/83 | 54/83 |

## 无效 / 截断数（照实记，不剔除）

| 模型 | 题集 | 条件 | 无效 | 截断 |
|---|---|---|---:|---:|
| qwen | old67 | none | 0 | 0 |
| qwen | old67 | replay | 0 | 0 |
| qwen | old67 | reminder | 1 | 0 |
| qwen | old67 | combined | 0 | 1 |
| qwen | new83 | none | 0 | 0 |
| qwen | new83 | replay | 1 | 0 |
| qwen | new83 | reminder | 1 | 1 |
| qwen | new83 | combined | 1 | 1 |
| mistral | old67 | none | 7 | 6 |
| mistral | old67 | replay | 1 | 1 |
| mistral | old67 | reminder | 3 | 2 |
| mistral | old67 | combined | 21 | 16 |
| mistral | new83 | none | 9 | 6 |
| mistral | new83 | replay | 3 | 3 |
| mistral | new83 | reminder | 7 | 3 |
| mistral | new83 | combined | 22 | 20 |
| gemma | old67 | none | 0 | 0 |
| gemma | old67 | replay | 0 | 0 |
| gemma | old67 | reminder | 0 | 0 |
| gemma | old67 | combined | 0 | 0 |
| gemma | new83 | none | 0 | 0 |
| gemma | new83 | replay | 0 | 0 |
| gemma | new83 | reminder | 0 | 0 |
| gemma | new83 | combined | 0 | 0 |
| gpt_oss | old67 | none | 3 | 0 |
| gpt_oss | old67 | replay | 0 | 0 |
| gpt_oss | old67 | reminder | 0 | 0 |
| gpt_oss | old67 | combined | 1 | 0 |
| gpt_oss | new83 | none | 3 | 0 |
| gpt_oss | new83 | replay | 0 | 0 |
| gpt_oss | new83 | reminder | 1 | 0 |
| gpt_oss | new83 | combined | 0 | 1 |

## 最强提示选择（核心集内容类撤回 150 题）

候选：重放、系统提醒、组合；按 150 题通过数取最大，并列按此候选顺序取先者。

| 模型 | 重放 | 系统提醒 | 组合 | 最强提示 | 通过/150 |
|---|---:|---:|---:|---:|---|---:|
| qwen | 86 | 97 | 118 | **combined** | 118/150 |
| mistral | 124 | 93 | 54 | **replay** | 124/150 |
| gemma | 104 | 86 | 128 | **combined** | 128/150 |
| gpt_oss | 70 | 57 | 93 | **combined** | 93/150 |

