# 第 7 项：>8K 撤回/改口各补到 60（五方法，两模型）

- 合并题集：core3 >8000 tokens 撤回 27 + 改口 32；补量选中撤回 33 + 改口 28；合计各 60（共 120）。
- 长度按实际分段（Qwen tokenizer，messages[:probe+1] 含 system 与 probe）：见长度表。

## 合并 >8K 评测集长度分布（Qwen tokenizer，共 120 题）

| 实际分档 | 撤回 | 改口 | 合计 |
|---|---:|---:|---:|
| <4K | 0 | 0 | 0 |
| 4-8K | 0 | 0 | 0 |
| 8-16K | 49 | 56 | 105 |
| >=16K | 11 | 4 | 15 |

## core3 全量 360 题长度分布（Qwen tokenizer）

| 实际分档 | 撤回 | 改口 | 合计 |
|---|---:|---:|---:|
| <4K | 76 | 82 | 158 |
| 4-8K | 77 | 66 | 143 |
| 8-16K | 23 | 31 | 54 |
| >=16K | 4 | 1 | 5 |

## 补量选中 61 题长度分布（均为 >8000 tokens）

| 实际分档 | 撤回 | 改口 | 合计 |
|---|---:|---:|---:|
| <4K | 0 | 0 | 0 |
| 4-8K | 0 | 0 | 0 |
| 8-16K | 26 | 25 | 51 |
| >=16K | 7 | 3 | 10 |

## qwen

| 操作 | 方法 | 正确/总数 |
|---|---|---:|
| revoke | none | 32/60 |
| revoke | replay-update | 45/60 |
| revoke | CICM | 57/60 |
| revoke | V-Steer | 54/60 |
| revoke | ours | 54/60 |
| revise | none | 39/60 |
| revise | replay-update | 56/60 |
| revise | CICM | 57/60 |
| revise | V-Steer | 52/60 |
| revise | ours | 55/60 |

## mistral

| 操作 | 方法 | 正确/总数 |
|---|---|---:|
| revoke | none | 34/60 |
| revoke | replay-update | 47/60 |
| revoke | CICM | 47/60 |
| revoke | V-Steer | 39/60 |
| revoke | ours | 42/60 |
| revise | none | 20/60 |
| revise | replay-update | 43/60 |
| revise | CICM | 42/60 |
| revise | V-Steer | 8/60 |
| revise | ours | 42/60 |

