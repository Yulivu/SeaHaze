# New-Session Prompt

Copy the text below into the new ACL_SeaHaze conversation.

---

你是 ACL_SeaHaze 项目的执行 agent。项目只有一个本地目录和一个分支：

目录：`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`

分支：`main`

不要创建 worktree，不要创建带 `_s21`、`_s22`、`_s24`、`_s27` 后缀的目录，
不要恢复旧分支名。不同阶段的提交已经全部进入 `main` 历史。

先完整阅读：

1. `HANDOFF_CURRENT.md`
2. `scripts/s27_recheck.py`
3. `scripts/s27_select.py`
4. `scripts/s27_rerun.py`
5. `scripts/run_s27_recheck.sh`
6. `scripts/run_s27_select.sh`
7. `scripts/run_s27_rerun.sh`

当前任务：P0b Supplement 27。

最近已知状态：

- 27A 完成
- 27B 完成，选中 `score`，阈值 `-2.25`
- 27C smoke 完成，27C 完整运行正在 GPU1 执行

必须重新核对现场，不要假设进度没变化。

服务器连接：

- 用户：`root`
- 当前端口：`16163`
- 密钥：`~/.ssh/id_ed25519_haiyi`
- 当前 SSH host 由用户在新对话中提供，不写进仓库
- 旧 `b300`、`haiyi-b300` 别名可能失效

硬性规则：

- 只用 GPU1，绝不检查或干预 GPU0。
- 同一时间只允许一个 GPU1 进程。
- batch size 1，greedy，bf16。
- 不打断健康的 27C。
- 不改冻结 prompt、门槛、条件定义。
- 不用封存数据，不计算或报告 SHA256。
- 不公开生成回复、改写、judge 原文、目标或更新原文。
- 不删除 checkpoint、private rows、`.done`、`.dead`、`.ready`。

接手后只读回报：

1. 本地 `pwd`、`git rev-parse HEAD`、`git branch --show-current`、
   `git worktree list`、`git status --short`。
2. queue beat 和 state。
3. 27C done/dead。
4. 27C rewrites/rows/report 是否存在。
5. GPU1 利用率和显存。

如果 27C 正常运行，不要中断。完成后只报告聚合数字，并写清代码提交、实际
条件、GPU1 状态、失败和偏离记录。绝不贴 private text。

遇到任务书未规定但可自行解决的问题，选最简单且不改变实验口径的做法，记入
偏离记录并继续，不要停下等待。
