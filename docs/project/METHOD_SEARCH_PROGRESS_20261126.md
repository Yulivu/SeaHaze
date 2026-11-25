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

## 后续更新：r3 替代方案 smoke 通过、定位门失败（01:54 CST）

- 新算法 commit `c2a63244ee4b909d977dfdf9d5691946adc4b71d` 经 bundle 快进到
  B300；远端相关 pytest 20 passed、Ruff passed，代码树干净。唯一新目录
  `$PROJECT_DATA/runs/method-search-20261126-r3/`，manifest 固定开发 30（保持/
  修改/撤回各 10）、保留 25；保留集没有参与任何提示、门槛或运行。
- 3 例 smoke 结构有效 3/3，`CONTINUE`，8 calls，平均 1.027 秒。supervisor
  随后按冻结协议完成全部 30 个开发基础对话；`links.jsonl` 30/30 行完整，
  parse 状态 `ok` 27、`ambiguous_update_lists` 3。定位门最终
  `STOP_LOCALIZATION_GATE_FAIL`；回答评分 `NOT_RUN`，保留集未触碰。
- 核心配对结果：变化组正确更新—旧规则—关系三元组 **0/20**（修改 0/10、
  撤回 0/10）；方法预测 3 个旧消息、命中 0，故 pair precision **0/3**、
  recall **0/20**。BM25 仅收到 1 个预测更新查询，且该 query 不是 gold update，
  因而 top-1/top-5 有效分母为 0，召回为 `null`，不能据此判断 BM25 在正确
  更新条件下的候选排序。保持组误触发 0/10，但新方法在保持组和大多数变化组
  均输出空链接，不能把零误触发解释为有用的安全性。
- 对私有 `links.jsonl` 做只读独立汇总：30 行、27 `ok`/3 ambiguous、1 个预测
  update ref、3 条关系（MODIFY 1、WITHDRAW 2），35 calls、169,567 tokens、
  15.665 秒；与 `localization_metrics.json` 的分子分母和耗时相符。未打印或读取
  对话/生成文本；原始生成从未保存。
- 额外只读 CPU 组件诊断（同一固定开发 30 中的 20 个变更样本）：把标注的
  gold update ref **仅作为 BM25 查询条件**，并不送入模型或运行中的定位器；
  BM25 对 gold old ref 的 top-1 为 **19/20**、top-5 为 **20/20**。简单最近旧
  用户消息（严格早于 update 的最新用户消息）top-1 为 **0/20**。该离线
  `oracle-update` 条件检索在同一小型已观察开发集上显示 BM25 retrieval 组件
  明显强于 recency 控制；它暴露的可行路线是改进更新消息自动识别，再调用
  BM25。它不验证自动更新识别、关系核验、干预效果或泛化，不是端到端方法的
  正向结果，也不能用于声称胜过强方法。运行只调用现有
  `bm25_old_candidates`/`ideal_location` 做 CPU 统计，无模型、无新文件、无
  prompt 调整，GPU1 保持空闲。
- 同 30 ID 旧 detector：旧消息预测 22、命中 0/20（保持 7 个误报，修改预测 4，
  撤回预测 11）；因此本次没有观察到相对该基线的定位改善。BM25 top-1 直接
  选择只产生 1 个候选、命中 0，样本条件同样不足。探索定位门要求 14/20，
  实际 0/20，明显失败。按任务书 §6、§9 立即停止本轮，不启动回答评分、不
  做保留集、不追加方法版本；历史自检 3 `NOT_VERIFIABLE`、M 自检 5
  `INVALID_M_U_SELF_CHECK` 原样保留。
- 成本/资源：开发阶段 35 model calls、169,567 input tokens、worker elapsed
  26.841 秒、记录的生成 elapsed 合计 15.665 秒；smoke 另 8 calls、13,627
  tokens、生成 elapsed 合计约 3.08 秒。supervisor 总墙钟 50.452 秒。GPU 利用
  时间没有被独立计时，不能把以上墙钟等同精确 GPU-hours；各阶段远小于 10 GPU
  小时上限。结束后 GPU1 空闲 274,114 MiB、无 compute app，cgroup anon 约
  4.59 GB、`oom_kill=0`；没有启动其他任务。r1/r2 失败输出与 r3 全部保留。
- StateMem（arXiv:2608.19652）全文方法核对已补入 pivot：§5 状态单元/supersession/
  dependency recheck，§6.4 与 Appendix F 的 answer-time state-trace wrapper 和
  length/cost-matched control 与本方向高度重叠；目前没有经近邻审查后可明确主张
  的新颖方法差异。完整论文支持重叠风险，不代表独立复现。
- 自动化核对：旧监控保持 paused；30 分钟方法监控与 10:32 CST 截止汇总仍 active，
  均绑定旧 session。其方法监控指令要求定位 gate 失败即停止，不应再启动 GPU；
  截止汇总只读核查，不构成新实验授权。
- 本轮没有取得真实、可复现且明显优于对照的正向效果信号；仅验证新管线可执行，
  这不是科学效果。下一方法/任何新 GPU 方案均须先有新授权和重新冻结的协议，
  不从本次失败数据继续调参。

## 最终更新：lexical v2 开发通过、内部保留失败（02:12 CST）

本节覆盖前文“尚无完整 30 例结果”的历史状态；前文保留为当时记录。

- **执行顺序及版本：** lexical v1 开发定位失败后，只按预先记录的唯一修正
  将关系核验提示收紧为同一持续状态的明确直接变更；词面线索、最近五条候选、
  BM25 top-1、模型和数值门槛不变。代码 commit `478f39c8a99d7d87d3f4b907029a52442e547aae`。
  v2 先完整跑 30 个开发基础对话并通过定位门，随后按冻结代码一次性跑完 25 个内部保留。
  两分区基础对话 ID 不重叠；这些历史 Stage-A 数据此前已被观察，保留集不是独立新数据。
- **v1 开发失败：** 30/30 结构有效；变化组正确配对 17/20，pair precision
  0.630、recall 0.850；保持组误触发 4/10。未评分、未运行保留集。
- **v2 开发门通过（仅探索筛选）：** 30/30 结构有效；变化组配对正确 17/20，
  precision 17/18=0.944、recall 17/20=0.850；保持误触发 1/10。旧消息集合 F1：
  方法 0.919（17 命中/17 预测/20 真值），同样本未过滤 BM25 top-1 0.315，缓存旧检测器 0。
  gate 标记仍为 `formal_evidence=false`、`positive_signal=false`；没有回答评分。
- **v2 内部保留失败（最终验收）：** 25/25 结构有效；18 个变化基础对话正确配对
  12 个（修改 4/8、撤回 8/10），pair precision 12/17=0.706、recall 12/18=0.667；
  保持组误触发 3/7。旧消息集合 F1 为 0.750（12 命中/14 预测/18 真值），高于
  同样本未过滤 BM25 top-1 的 0.238 和缓存旧检测器的 0。虽然集合 F1 对两项简单
  基线有明显点估计增益，但预设正向门要求至少 13/18 正确、precision/recall 各至少
  0.70、保持误触发至多 1/7；实际未达正确数、recall 和保持门。因此不可把该点估计
  称为通过或可靠的普适改善，也不能从保留结果再调参。
- **最窄可支持的解释：** 最近五条词面候选 + BM25 + 成对核验在这两个小型、已观察
  分区中压低了直接 BM25 的旧消息集合误报，尤其开发集表现较好；但内部保留召回下降，
  且保持组误触发增至 3/7，说明安全精度/跨组稳定性尚不够。系统可运行不等于方法有效；
  也没有与 StateMem 类 state-trace、成本匹配 wrapper 或回答干预效果比较。
- **调用与资源：** v1 开发 133 次定位调用/23,955 输入 tokens；v2 开发
  133/30,738；v2 保留 115/26,919；三批定位生成逐行计时合计 40.234 秒。supervisor
  记录的对应墙钟合计 117.550 秒（不含旧 r1/r2；其旧记录约 63 秒和 35 秒）。这不是
  GPU 利用率积分，不能据此报告精确 GPU-hours。最终只读检查：授权 GPU1 空闲、无 compute
  app、`oom_kill=0`；未启动答案评分。
- **输出与代码：** 开发、保留原始私有指标、manifest、gate、supervisor 状态和日志分别保留
  在 `$PROJECT_DATA/runs/method-search-20261126-lexical-dev-v2-r1/` 与
  `$PROJECT_DATA/runs/method-search-20261126-lexical-reserve-v2-r1/`；未读取/输出对话和模型原文。
  v2 代码已在 commit `478f39c` 经 bundle 快进同步到 B300；本地与 B300 定向测试此前均
  21 passed，Ruff、`py_compile`、完整本地 pytest（1 个 tokenizer 依赖测试跳过）通过。
  工作树中既有 `S10_PROGRESS_20261125.md` 修改及 `EXECUTOR_BRIEF.md`、`PLANNER_STATUS.md`、
  `SUPPLEMENT_11.md` 未跟踪文件均保留，未暂存或改动。
- **停止：** 不继续用这 25 个内部保留样本迭代，不启动新的 GPU 任务。若继续研究，需新的
  独立数据、预冻结的召回/保持安全门、强状态追踪与同预算对照，并获得新的运行授权。
