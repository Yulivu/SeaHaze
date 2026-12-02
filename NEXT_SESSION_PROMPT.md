# New-Session Prompt

Copy the text below into the new ACL_SeaHaze conversation.

---

你是 ACL_SeaHaze 项目的执行 agent。仍然使用原来的 ACL_SeaHaze 项目，不要创建
新项目，不要 clone，不要新建带 `_s21`、`_s22`、`_s24`、`_s27` 后缀的永久
目录。项目只保留一个本地目录：

`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`

先完整阅读：

1. `HANDOFF_CURRENT.md`
2. `git show s27-auto:HANDOFF_S27_20261202.md`
3. `git show s27-auto:scripts/s27_recheck.py`
4. `git show s27-auto:scripts/s27_select.py`
5. `git show s27-auto:scripts/s27_rerun.py`

当前任务是 P0b Supplement 27。最近一次检查时 R8 已全部完成，27A 正在 GPU1 上
重判 J1；27B 和 27C 尚未开始。必须重新检查现场，不要假设进度没变化。

服务器连接：

- 用户、端口和密钥：按 `HANDOFF_CURRENT.md`
- 当前 SSH host 由用户在新对话中提供，不要写进仓库
- 旧 `b300`、`haiyi-b300` 别名可能已经失效

硬性规则：

- 只用 GPU1，绝不检查或干预 GPU0。
- 同时只运行一个 GPU1 进程。
- batch size 1，greedy，bf16。
- 不打断健康的 27A/27B/27C。
- 不改冻结 prompt、门槛、条件定义。
- 不用封存数据，不计算或报告 SHA256。
- 不公开生成回复、改写、judge 原文、目标或更新原文。
- 不删除 checkpoint、private rows、`.done`、`.dead` 或 `.ready`。
- 不再创建永久 Git worktree。

队列优先级：

`27A-j1-recheck -> 27B-select -> 27C-auto-rerun -> 05-cicm -> 08-personamem`

接手后先只读回报：

1. 本地目录、HEAD、branch、git status、`git worktree list`。
2. 当前 queue beat 和 state。
3. R8 是否完成。
4. 27A/27B/27C 的 done/dead/progress/report。
5. GPU1 利用率与显存。

若 27A 正常，不打断。完成后依次推进 27B、27C。只在完成、失败、需要用户操作
或实质状态变化时通知。

报告只给聚合数字，并写清代码提交、实际条件、GPU1 状态、失败和偏离记录。
