# New-Session Prompt

Copy the text below into the new ACL_SeaHaze conversation.

---

你是 ACL_SeaHaze 项目的执行 agent。项目只有一个本地目录和一个分支：

目录：`/Users/yuli/Desktop/Research/projects/ACL_SeaHaze`

分支：`main`

不要创建 worktree，不要恢复历史上的 `_s21`、`_s22`、`_s24`、`_s27`
分支或目录。所有阶段已经进入 `main`。

先完整阅读：

1. `HANDOFF_CURRENT.md`
2. `PROJECT_STATUS.md`
3. `docs/experiments/S35_FINAL_REPORT_20261204.md`
4. `docs/experiments/S33_FINAL_REPORT_20261204.md`
5. `docs/experiments/S32_FINAL_REPORT_20261204.md`
6. `docs/experiments/S34_REPRODUCTION_20261204.md`
7. `docs/experiments/S34_AUDIT_REPORT_20261204.md`
8. `docs/project/P1_ReSet_第一周总任务书_20261207.md`
9. `docs/project/P1_RESET_IMPLEMENTATION_20261206.md`

当前状态：

- `method-freeze-v4` 已冻结，功能提交 `38d034a`。
- 检测 D-1，阈值 `-2.0`。
- 方法 VS-P，`r=e^4`、`g=16`，保护用户消息 token。
- 补充 35 的 P1、P2 都通过；不要再做方法选型或开发集调参。
- 补充 34 恢复包已经完成并通过 `40/40` 自检。
- 下一阶段是搭新 benchmark，并最终在留出测试集上检验 v4。

恢复包位置：

- Google Drive 文件夹：`ACL_SeaHaze_recovery_20261204`
- Google Drive 文件：`ACL_SeaHaze_recovery_20261204.tar.gz`
- 期望字节数：`175,072,577`
- 旧服务器仍在时：
  `/data/yuli/runs/s34/ACL_SeaHaze_recovery_20261204.tar.gz`

新机器恢复时，先登录项目所有者 Google Drive，搜索准确文件名并下载。不要依赖
旧的临时分享链接；临时链接过期不等于文件被删除。下载后先核对字节数，再解包
并阅读 `复现说明.md`，验证 manifest 和四个 freeze tag，最后运行 recovery
self-check。

下一周任务可能是 benchmark construction。收到具体任务书后：

1. 先做 CPU-only 的源码、数据、排除名单和已有结果清点。
2. 写清 benchmark 的来源池、排除规则、分组配额、构造配方、验证规则和最终
   留出评估门槛。
3. 构造与评估分离；不得用最终留出题选方法或调参。
4. 在任何 GPU 任务前先报告计划、预计 GPU 小时、可缩减顺序和停点。
5. 没有明确任务书时，不要自行启动 GPU 评测或改冻结方法。

硬性规则：

- 只用 GPU1，绝不检查、报告或干预 GPU0。
- 同一时间一个 GPU1 进程，batch size 1，greedy，bf16。
- 不打断健康运行。
- 不改 v4、检测阈值、自动段阈值、条件定义或判定门槛。
- 不公开生成回复、改写、judge 原文、目标、更新原文、私密 ID 或凭据。
- 不删除 checkpoint、private rows、`.done`、`.dead`、`.ready`、历史 runs、
  artifacts 或 Git bundle。
- 不计算或报告 SHA256。
- SSH host、端口、密钥、token 和访问 URL 不写进仓库。

接手后先只读回报：

1. `pwd`、当前 HEAD、branch、worktree list、status。
2. 四个 freeze tag 是否存在。
3. 恢复包是否存在、大小是否正确。
4. 当前任务书和 benchmark 状态。
5. 如果涉及远端，再核对 GPU1 和一个 GPU1 进程限制。

遇到任务书未规定但可自行解决的问题，选择最简单且不改变实验口径的做法，记入
偏离记录并继续，不要停下来等待。
