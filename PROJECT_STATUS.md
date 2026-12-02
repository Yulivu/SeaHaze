# Project Status

## 最新现状（2026-11-26，覆盖下方历史快照）

- **目标：** 长对话中用户修改或撤回旧规则后，让模型遵循当前有效状态，同时不破坏
  没有变化的规则；要找真正有技术内容的模型/推理方法，而不只是定位流水线。
- **当前结论：还没有找到通过验证的方法。** 原补丁和 U 路线没有达成目标：独立 U
  规则 U1 失败、知识任务预设 fallback U2 失败；U3 不适用。历史自检 3
  `NOT_VERIFIABLE`、历史 M 自检 5 `INVALID_M_U_SELF_CHECK`，不能用新诊断补作通过。
  停止的 M 只有 40/240 行、无 gate；不恢复 M 或旧 T 等待链。
- **最近小试：** 词面变化线索（最近 5 条）+ BM25 top-1 + Qwen 成对关系判断，仅测试定位，
  属于启发式检索加模型分类，不是模型内部新机制。v2 在开发 30 例通过定位筛选：
  变化组正确配对 17/20，precision 17/18，recall 17/20，保持误触发 1/10。
  固定后一次性评估内部保留 25 例：正确配对 12/18，precision 12/17、recall 12/18，
  保持误触发 3/7，未过预设门。旧消息集合 F1 为 .750，高于同样本未过滤 BM25 .238 和旧
  检测器 0；此 F1 只统计变化组，不能掩盖保持组误报。没有测试最终回答或自由生成，
  没有胜过强基线的证据；两部分均来自已观察数据，保留集不是独立新测试。
- **可用线索，不是已证明的机制：** 55 段中，完整上下文下修改/撤回候选评分 pooled
  错误分别 33/54、47/60；已知标注旧位置的理想删除分别为 0/54、0/60。这里是候选评分，
  不是生成错误率；理想删除使用标签，不能部署，也不能证明具体内部机制或自动方法有效。
  这提示值得研究旧信息是否干扰回答，但仍需做模型内部和因果对照。
- **方向讨论状态：** 当前考虑模型内部识别变化冲突，再按问题与冲突证据对内部注意力或
  KV 做局部、可撤销干预；这是未验证假设，尚未证明新颖，也没有冻结为方法。此前 U 已测
  过删除旧信息的对比评分与放大/削弱，结果失败；不能把普通反事实对比解码当成新方向。
  需先区分定位错误和模型受干扰，比较直接提示、同预算状态追踪、等成本对照；保持组、
  历史查询、其他信息的损害及自然表述不能忽略。旧内部保留集已揭晓，不再当独立测试。
- **运行边界：** 本轮已经停止；讨论不等于授权新实验。要继续训练或 GPU 小试，须先确认
  新方案、数据、预算与资源许可，不覆盖原始结果。最近代码 commit `478f39c`；结果详情见
  `docs/project/METHOD_SEARCH_PROGRESS_20261126.md` 和 `docs/project/METHOD_SEARCH_LEXICAL_PROTOCOL_20261126.md`。

---

## 历史快照（早期 Batch 1 准备阶段，非当前状态）

Project: ACL SeaHaze: write-time version arbitration in long conversations
Phase: batch1-code-ready-waiting-launch

## Frozen decisions

- Venue target: ACL 2027 main long paper through ARR.
- First round answers the four questions in the P0b taskbook.
- Stop after each failed stage gate; do not spend compute on later stages.
- Primary model: `Qwen/Qwen3-8B`, thinking disabled.
- Owner-reproduction model: `Qwen/Qwen3-4B`.
- Seed: `20261122`.
- Attention: SDPA unless a later approved run explicitly selects FA2.
- Hyperparameters are not tuned.
- Effective-question threshold: 20.
- Stage A includes the 50-message PIPPA refusal check.
- The 2026-11-23 supplement removes the 4K/8K/16K context ladder; full context
  stays capped at 24K tokens.
- Every code change is committed locally before execution; result notes record
  the commit.
- The 2026-11-23 supplement makes recursive no-prior residual writing the main
  method and adds ritual-rule validity as the first-priority Stage D source.
- The latest 2026-11-23 supplement limits this round to Batch 1: rituals,
  PIPPA state, knowledge update, B2/B3/C, and 18 ritual D items only.

## Current work

Local implementation and synthetic tests are passing. The Pro6000 setup is
complete: code, project environment, datasets, official PatchKV code, and both
Qwen3 models are installed and manifest-verified.

No Stage A-D experiment or model forward run has started. Batch-1 code and
preflight self-checks are complete. Scheduling policy selects an allowed GPU
with sufficient shared memory; if only one has headroom, A -> B -> C -> D runs
serially. The user has not yet authorized the launch after this latest
revision.

## Next allowed action

Wait for explicit experiment approval. Do not run any Stage A-D experiment or
GPU research task before that approval.
