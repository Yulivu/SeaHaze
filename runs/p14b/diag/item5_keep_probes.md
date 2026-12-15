# 第 5 项：R4/R8 撤回/改口题上保持探针（五方法）

题数 240（R4/R8 × 撤回/改口 四格各 60）；同一探针，none 复用第 4 项不干预。

## qwen

| 操作 | R | 方法 | 保持正确/总数 | 有效 |
|---|---:|---|---:|---:|
| revoke | 4 | none | 49/60 | 60/60 |
| revoke | 4 | replay-update | 49/60 | 60/60 |
| revoke | 4 | CICM | 47/60 | 60/60 |
| revoke | 4 | V-Steer | 51/60 | 60/60 |
| revoke | 4 | ours | 50/60 | 60/60 |
| revoke | 8 | none | 55/60 | 60/60 |
| revoke | 8 | replay-update | 53/60 | 60/60 |
| revoke | 8 | CICM | 51/60 | 60/60 |
| revoke | 8 | V-Steer | 55/60 | 60/60 |
| revoke | 8 | ours | 54/60 | 60/60 |
| revise | 4 | none | 47/60 | 60/60 |
| revise | 4 | replay-update | 48/60 | 60/60 |
| revise | 4 | CICM | 45/60 | 60/60 |
| revise | 4 | V-Steer | 45/60 | 60/60 |
| revise | 4 | ours | 46/60 | 60/60 |
| revise | 8 | none | 54/60 | 60/60 |
| revise | 8 | replay-update | 53/60 | 60/60 |
| revise | 8 | CICM | 54/60 | 60/60 |
| revise | 8 | V-Steer | 53/60 | 60/60 |
| revise | 8 | ours | 53/60 | 60/60 |

## mistral

| 操作 | R | 方法 | 保持正确/总数 | 有效 |
|---|---:|---|---:|---:|
| revoke | 4 | none | 33/60 | 54/60 |
| revoke | 4 | replay-update | 15/60 | 57/60 |
| revoke | 4 | CICM | 29/60 | 53/60 |
| revoke | 4 | V-Steer | 34/60 | 55/60 |
| revoke | 4 | ours | 30/60 | 53/60 |
| revoke | 8 | none | 37/60 | 51/60 |
| revoke | 8 | replay-update | 25/60 | 60/60 |
| revoke | 8 | CICM | 29/60 | 53/60 |
| revoke | 8 | V-Steer | 41/60 | 54/60 |
| revoke | 8 | ours | 38/60 | 52/60 |
| revise | 4 | none | 28/60 | 53/60 |
| revise | 4 | replay-update | 24/60 | 55/60 |
| revise | 4 | CICM | 31/60 | 53/60 |
| revise | 4 | V-Steer | 25/60 | 52/60 |
| revise | 4 | ours | 31/60 | 53/60 |
| revise | 8 | none | 42/60 | 53/60 |
| revise | 8 | replay-update | 34/60 | 59/60 |
| revise | 8 | CICM | 40/60 | 56/60 |
| revise | 8 | V-Steer | 43/60 | 55/60 |
| revise | 8 | ours | 42/60 | 54/60 |

