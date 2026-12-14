# dev3 本地接线进度（2026-12-13）

四个入口和串行 `all` 已接入本地实现，使用方式与未完成项见
`docs/project/DEV3_READY_USAGE_20261213.md`。仅做 CPU 开发和测试，没有加载模型、
连接服务器、访问 sealed 数据或生成正式结果；不得把代码接线等同于 GPU 验收。

## 当前实现

- 46 条双家自检、单家及从已完成断点重建的共同正确统计；独立自检不依赖原题或行为模型。
  不提供未获批准的通过线。用户若要将自检用于
  重出放行，须在输出前提供并绑定批准的阈值文件。
- 按原历史事件和位置回放有效约定，程序指定 k/新值/难度，逐轮生成与双盲列表判官，
  撤回另作无替换检查；同轮缺失生成和盲票分别批量提交，已保存结果不重复推理。
  历史 129/44 与新题 a-only 政策分开。缺少完整事件不猜测。
  通过的 44 条才能组合新版，并检查消息差异、两种行为模型的 tokenizer 准备和完整
  256-token 行为生成余量。
- 单卡全量列表定位、逐项 HF forward 断点、对侧折阈值、预测位置的 none/v4/CICM
  生成，以及不使用金标位置的干预。UNKNOWN 保留预测链接并回退冻结 v4。
  每次定位调用每个断点目录只扫描一次，不随历史数反复全目录扫描。
- 新版 65 题核对 41 条更新传播和 24 条不变，分别运行 none/v4/CICM 并程序判分。
  `all` 让 Qwen 自检与首轮重出复用引擎、让每个行为模型的定位与误伤共用权重。
- 各阶段按输入、代码、模型和配置绑定私有逐条断点，CPU 测试覆盖中断后补缺、身份
  变化和已完成报告与断点不一致。生成批次未返回时，尚未保存的结果仍需补跑。
- 下载交错优化：入口支持单家自检及单行为模型定位与共享误伤；重出首轮贪心、后续
  用固定逐题种子采样，判官仍贪心；可显式启用仅适用于可信不可变快照的模型摘要缓存。
  具体约束见 `DEV3_READY_USAGE_20261213.md`。这些仅经 CPU 测试，真实 GPU 尚未验收。

## 未完成 / 禁止宣称

- 未恢复原 441 题、历史事件记录、旧 P13 detector 断点；因此没有核验历史划分、
  7 道较复杂的历史回放或新版 65 题。归档事件格式及其转换也未验证。
- 定位现可对相同历史复用本阶段新断点，但**还不能导入旧 P13 detector 断点**，
  会用 HF forward 补算。四个真实 GPU 路径、真实模板、Mistral 选项 token、显存、
  跨机断点和阶段耗时均未测试。
- 阶段私有远端推送和远端摘要核验尚未接通；不能将本地状态称为已同步。旧
  `core3_event_gate` 仍是旧两两判官，新的 core3 建集验收尚未接通；dev3 重出不代表
  core3 获准。正式 core3 和 sealed 仍分别需要 `APPROVE_CORE3` 和 `APPROVE_SEALED`。

## CPU 验证和工作树

项目已有 `.venv` 使用 Python 3.12（GPU/冻结实验例外）；相关测试 **407 passed**，
本次文件 Ruff、`git diff --check`、统一入口 `--help` 及 `all`/独立入口计划通过。
模拟回复仅用于恢复测试，不是模型结果。新增覆盖批量中断续跑、完整批缺失、双家共同
统计、定位断点扫描次数，以及 `all` 与独立误伤阶段清单相同；未做全链路真实数据测试。

- 新增主要入口与 worker：`scripts/reset_dev3_{ready,qwen_first,reissue,reissue_worker,reissue_run,versions,behavior_worker,locator_run,noninterference_run}.py`，
  `scripts/reset_{list_judge_selfcheck,list_locator_worker,list_selected_backend,noninterference_backend,selected_v4}.py`，
  `src/seahaze/reset/private_checkpoints.py`，以及对应 `tests/test_reset_dev3*.py` 等测试。
- 修改：`scripts/reset_{core3_construction,locator_e2e,pair_selected_generate_split}.py`、
  `src/seahaze/reset/{core3_hard_gates,core3_no_replacement,fresh_assembly,list_locator,update_prompts}.py`、
  `tests/test_reset_list_judge_selfcheck.py`。`reset_locator_e2e.py` 的提示末句修改和
  `reset_core3_construction.py` 的部分改动在本轮之前已存在，均保留。
- 新增本文、使用说明和配置示例；其余已有未提交及未跟踪资料保留。当前 `main`、HEAD
  `0365067`，所有本轮改动未提交；只有主工作树，没有新建兄弟项目目录。
