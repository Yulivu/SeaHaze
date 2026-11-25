# 方法搜索执行进度（2026-11-26）

## 当前状态

- **阶段：** 3 例分层 smoke 已完成；门控失败，状态 `STOPPED_SMOKE_GATE`。
- **下一阶段：** 未启动。30 例开发集定位和回答评分均未执行；保留集未触碰。
- **运行：** `$PROJECT_DATA/runs/method-search-20261126-r1/`，代码 commit
  `f7736b8b765c2b44dc9a7f7625aa9628a2bafc14`。服务器 supervisor PID
  `309913`、其 smoke 子进程 PID `309921` 均已退出。GPU1 当前无计算进程。
- **停止原因：** smoke 中 0/3 行的状态为 `ok`（两行 `invalid_schema`、
  一行 `parse_error`），低于至少 2/3 的预设继续门槛。没有保存或输出模型
  生成原文；现有日志仅含阶段、状态、ID、token 数和耗时。

## Smoke 记录

| 安排 | 行数 | 有效结构化响应 | 状态 |
|---|---:|---:|---|
| hold | 1 | 0 | `invalid_schema` |
| modify | 1 | 0 | `parse_error` |
| withdraw | 1 | 0 | `invalid_schema` |
| **合计** | **3** | **0** | **STOP** |

- 输入 token 数分别为 5,607、5,462、2,155；无例子超过 24,000 token 上限。
- 每例生成调用耗时分别约 5.282、14.346、1.189 秒；合计约 20.817 秒。
-  supervisor 启动时间为 01:17:18 CST，01:18:21 CST 检查时已结束，运行
  墙钟时间不超过约 63 秒；这不等同于 GPU 利用时间。
- preflight 时授权 GPU UUID 正确、空闲 274,114 MiB，无 compute app；cgroup
  anon 约 4.60 GB，`oom_kill=0`；项目盘可用约 1.63 TB。停止后 GPU1 无计算
  app，cgroup `oom_kill` 仍为 0。
- 没有证据区分是模型未遵循输出格式还是解析器与实际响应存在兼容问题；
  原文刻意未留存，故不把这次结果诊断为已确认的代码缺陷。没有重试、改
  prompt 或变更方法版本，也没有启动定位/评分阶段。

## 自动化与边界

- 30 分钟检查/有界 debug 自动化仍 active，绑定 session
  `ses_deeb92ec7ffeXiAIIGjBkDvmaC`；10:32 CST 汇总提醒仍 active。已核对
  该任务没有活跃 supervisor，不能因自动化触发而重复启动同一 run。
- 失败 run、日志、manifest、PID 文件和 `.supervisor.lock` 均保留；不清理、
  不复用输出目录。不得恢复旧 T 等待链或重启 M。
- 本次探索没有生成效果或正确率证据；不能声称方法有效，也没有可供回答
  评分的结果。后续方法/额外 GPU 运行须另行批准，不得自动延续。

## 文件与 Git

- 代码已提交并同步至 B300：`f7736b8`；B300 定向测试此前通过。
- 本进度文件及 handoff/taskbook 的最新状态更新尚未提交。
- `S10_PROGRESS_20261125.md` 的既有未提交修改，以及
  `EXECUTOR_BRIEF.md`、`PLANNER_STATUS.md`、`SUPPLEMENT_11.md` 等未跟踪
  用户文件均未改动或暂存。

## 后续更新：解析器复测失败与替代路线（01:49 CST）

- `r2` 为新目录、代码 `899b4131fc07aad8a29d991a50f66835d56a873c`，只在同一
  固定 smoke 三例上复测解析器修复；结果仍为 0/3 有效（hold
  `invalid_schema`，modify `parse_error`，withdraw `invalid_schema`）。输入分别
  5,607、5,462、2,155 tokens，三个定位调用合计约 20.22 秒；supervisor 墙钟
  约 35 秒。未保存生成原文，不能断定解析器是首轮失败根因。`r2` 状态仍
  `STOPPED_SMOKE_GATE`；没有跑 30 例定位/评分/保留集，旧 run 及 lock 保留。
- 按当前持续寻找可行方向的任务，冻结一条不同算法的有界路线：Qwen 识别更新
  编号（最多 5 个，否则整例安全回退），CPU BM25 top-5 召回更早用户消息，再逐对要求同一模型判断
  MODIFY/WITHDRAW/NONE；结构不唯一或标签无效则失败关闭。协议、阈值、文献
  边界见 `METHOD_SEARCH_PIVOT_20261126.md`。这不是对 r1/r2 的重试或调 prompt，
  也不证明方法新颖；仅在 3 例新 smoke 至少 2 例完整有效时，才按原门控进入
  30 例定位/评分。只允许一个新 run，不看生成原文、不调参、不动 reserve。
- 文献全文核读：LongMemEval §3.2、§4–5；StateMem §3、§5、§6.4；Zep §2.2.3。
  StateMem 在 supersession 与 answer-time state wrapper 上与目标直接重叠，且
  报告 length/cost matched control。因此 BM25+pairwise 当前仅定位实验/工程
  基线，不能据此声称新颖；即使开发集出现信号，也仍需与 state-trace 强基线比较。
- 远端截至 01:49 CST：B300 HEAD 仍为 `899b413`，GPU1 无 compute app、利用率 0、
  空闲 274,114 MiB；cgroup anon 约 4.59 GB、`oom_kill=0`；无该探索活跃进程。
  r1/r2 supervisor 与子进程均已结束。距离 10:30 CST 硬截止约 8 小时 41 分，
  总体仍服从累计最多 10 GPU 小时、只用 GPU1 与 sdpa 的边界。
