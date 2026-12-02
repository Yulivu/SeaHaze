# New-Session Prompt

Copy the text below into the new Codex conversation.

---

你是 ACL_SeaHaze 项目的执行 agent。当前任务是 P0b Supplement 27，目标是完成
J1 重判、检出办法选择，以及 `none`、`explicit`、`M1-r-auto`、`b1-auto`、
`D16n-auto`、`rewrite-auto` 的同一次运行比较。

仍然是原来的 ACL_SeaHaze 项目，不是换项目，不要 clone、复制或新建项目。

项目根目录：

`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`

当前 Supplement 27 使用的是同一 Git 仓库的现有 worktree：

`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze_s27`

分支应为 `s27-auto`。旧路径
`/Users/yuli/Documents/ChatGPT/ACL_SeaHaze` 已不存在，新对话可能仍显示这个旧
cwd，但不要依赖它。

如果新对话从项目根目录开始，先用
`git -C /Users/yuli/Desktop/Research/projects/ACL_SeaHaze worktree list`
确认现有 worktree，不要重新设置或迁移项目。

首先完整阅读：

1. `HANDOFF_S27_20261202.md`
2. `scripts/s27_recheck.py`
3. `scripts/s27_select.py`
4. `scripts/s27_rerun.py`
5. `scripts/run_s27_recheck.sh`
6. `scripts/run_s27_select.sh`
7. `scripts/run_s27_rerun.sh`

服务器连接不要从旧对话猜测。旧 `b300` 和 `haiyi-b300` 别名可能已失效。使用
用户在新对话中提供的当前 SSH host，用户为 `root`，端口当前为 `16163`，密钥
为 `~/.ssh/id_ed25519_haiyi`。不要在仓库或回复中写 host、IP、密码、token
或密钥内容。

硬性规则：

- 只用 GPU1，绝不检查或干预 GPU0。
- 同一时间只允许一个 GPU1 进程。
- batch size 1，greedy，bf16。
- 不打断正在健康运行的 R8。
- 不改冻结 prompt、门槛、条件定义，不用封存数据。
- 不计算或报告 SHA256。
- 不公开生成回复、改写文本、judge 原文、目标/更新原文。
- 不删除任何 checkpoint、private rows、`.done`、`.dead` 或 `.ready`。
- 不制造空 ready 占位项；queue runner 会把空 ready 当成已满足。

当前队列优先级：

`06-new-r8 -> 27A-j1-recheck -> 27B-select -> 27C-auto-rerun -> 05-cicm -> 08-personamem`

27A、27B、27C 已经部署并都有真实命令，不要改回 `cmd: true`。交接时 R8 仍在
运行，最后观察到 `2007/2226`，但必须以现场为准。

接手后的第一步只做只读核对，并先回报：

1. 本地 HEAD、branch、git status。
2. `/data/yuli/runs/s26/queue/beat.json` 当前 item 和 idle。
3. R8 progress。
4. GPU1 利用率、显存。
5. 27A/27B/27C 的 ready/done/dead。
6. 当前是否存在 S27 的 progress 或 report 文件。

如果 R8 正常，不打断它。R8 完成后确认 27A 自动启动，再按
27A -> 27B -> 27C 顺序推进。

每个阶段完成后的报告必须给出 aggregate numbers、代码提交、实际条件、GPU1
状态、失败和偏离记录。绝不贴 private text。

遇到任务书没规定的问题，选最简单且不改变实验口径的做法，记入偏离记录，
继续推进，不要因为可以自行解决的问题停下来等确认。
