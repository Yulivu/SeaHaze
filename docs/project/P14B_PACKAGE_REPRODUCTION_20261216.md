# ACL_SeaHaze P14b 发布包复现说明（2026-12-16）

本文件随发布包放在根目录 `REPRODUCTION.md`。包内仅含受控私有研究数据；不要提交、公开或再分发逐题对话与生成文本。

## 1. 环境与恢复

记录环境：Python 3.10.12、PyTorch 2.13.0+cu130、Transformers 5.17.0、B300 GPU；完整列表见 `environment/pip-freeze.txt`。包内不包含模型权重、缓存、凭据。Qwen 开源模型需另行准备本地快照（已知 revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`）。

```bash
# 在全新空目录解压发布包后，以下命令都在包根目录执行
git clone source/ACL_SeaHaze.bundle ACL_SeaHaze
git -C ACL_SeaHaze checkout "$(cat source/ACL_SeaHaze.commit)"

export PYTHONPATH="$PWD/ACL_SeaHaze:$PWD/ACL_SeaHaze/src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export RESET_ALLOW_LOCAL_MODEL=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
QWEN_MODEL=/path/to/qwen3.8-27b-model-snapshot
```

## 2. 协议（生成长度与思考开关）

- 官方评测协议（P7 §0）：模型自带聊天模板；系统提示是角色卡；贪心解码；对所有支持思考开关的模型在聊天模板里关闭思考；所有后端最多生成 **64** 个 token。
- 本包的 `demo/` 严格按该官方协议运行：`--conditions none,v4-given --max-new 64`。`scripts/s16_attention.py::_render_chat` 固定传 `enable_thinking=False`，`prepare` 固定传 `preserve_thinking=False`。
- 历史结果行如实保留各自的生成上限：core3 / Task 2 / Task 3 新题 `eval_new` 行内记录 `max_new_tokens=256`（贪心、思考关闭）；Task 3 注意力 runner 使用冻结常量 `MAX_NEW=256`。复现这些已保存行时不要更改历史设置；`demo/` 的 20 题是按主表 `none` 与 `v4-given` 回复均不超过 48 token 选出的，因此官方 64-token 重跑必须与主表逐题一致。
- 评测通过 = `score_reply` 的 `gated_correct`（raw 正确且 valid），与包内报告一致。

## 3. 全新空目录 GPU 演示集（一个开源模型，none 与 v4-给定位置）

演示集：core3 主表 10 个 `reset_type × operation` 格各 2 题，共 20 题；预期主表汇总为 `none` 10/20（valid 20、raw 10），`v4-given` 19/20（valid 20、raw 19）。

```bash
python -m scripts.dev3v2.p14b_release_demo \
  --items demo/items_private.json \
  --model "$QWEN_MODEL" \
  --family qwen \
  --conditions none,v4-given \
  --max-new 64 \
  --gpu 0 \
  --out <private-demo-output-dir> \
  --expected demo/expected_main_table.json
```

输出：
- `<private-demo-output-dir>/rows_private.json`（逐题私有行，只写入该目录；`--out` 权限 700、文件 600）；
- `<private-demo-output-dir>/summary.json`（仅汇总数字、耗时与 `comparison_to_main_table`）。

`comparison_to_main_table.all_match=true` 表示 20 题两条件的 n/present/pass/valid/invalid/raw 汇总以及逐题 `gated/raw/valid/old_match/new_match` 与主表保存值一致。

## 4. 每张表/报告的复现命令

以下命令均从包根目录执行（即当前目录含 `runs/` 与克隆出的 `ACL_SeaHaze/`）。报告只输出聚合数字，不打印题面或回复。

| 表 / 报告 | 复现命令 | 主要输出 |
|---|---|---|
| core3 主表（五方法 × 两模型 × R=1/4/8 × 撤回/改口） | `python -m scripts.dev3v2.p14b_core3_summary --run runs/p14b/core3/scale1 --out <out>` | `core3_table.md`、`core3_report.json` |
| Task 2 五方法聚合报告（含 CICM 摊开）、链状态与目标检查 | `python -m scripts.dev3v2.p14b_task2_report --root . --variant v1-maxnorm --cicm-spread-root runs/p14b/task2_spread/cicm_spread_v1-maxnorm --out <out>` | `REPORT.md`、`report.json`（`all_targets_pass=true`） |
| Task 3 扩展题本聚合报告（每格题数、来源对话、行为/探针） | `python -m scripts.dev3v2.p14b_expand_report --out runs/p14b/expand` | `runs/p14b/expand/report.json`、`REPORT.md`（覆盖包内副本；可在解压副本中运行） |
| Task 3 新题 7 条件最终报告（含按 `base_id` 聚类 95% CI） | `python -m scripts.dev3v2.p14b_expand_eval_report --root . --tier all`（分档可把 `all` 换成 `a`/`b`/`c`/`d`） | `runs/p14b/expand/eval_new/report/{report.json,REPORT.md}`（需四个注意力条件行齐全） |

### 4.1 生成/重放运行器命令（与包内保存行对应）

仅需复现聚合报告时不需要重跑模型；以下是产生包内行文件的 runner 命令，供需要重放时使用。均为贪心、思考关闭。

- Task 3 新题 prompt 三条件（Qwen/Mistral）：
  `python -m scripts.dev3v2.p14b_expand_eval_prompt --family qwen --gpu 0 --max-new-tokens 256 --out runs/p14b/expand/eval_new/prompt`
- Task 3 新题 4 个注意力条件（分档可加 `--tier a|b|c|d`，同 `--out` 可断点续跑）：
  `python -m scripts.dev3v2.p14b_expand_eval_attention --family qwen --gpu 0 --tier all --save-every 10 --out runs/p14b/expand/eval_new/attention`
- Task 2 `v1-maxnorm` 与 `CICM_spread` runner（需要 Task 2 计划与在线链候选，见包内 `runs/p14b/task2_spread/plan_private.json`）：
  `python -m scripts.dev3v2.p14b_task2_spread run --family qwen --gpu 0 --variant v1-maxnorm --out runs/p14b/task2_spread`
  `python -m scripts.dev3v2.p14b_task2_cicm_spread --family qwen --gpu 0 --out runs/p14b/task2_spread/cicm_spread_v1-maxnorm`
- Task 4 演示集准备（从 core3 主表确定性抽 20 题）：
  `python -m scripts.dev3v2.p14b_release_demo_prepare --release runs/p14b/core3/scale1/release_private.json --behavior-dir runs/p14b/core3/scale1/behavior/qwen --tokenizer-model "$QWEN_MODEL" --out demo`

## 5. 版本与边界

- 源码 commit 见 `source/ACL_SeaHaze.commit`；方法、阈值、候选/权重、提示与评分为已冻结设置。
- Task 3 新题注意力 4 条件在原打包时仍在按档位运行；只有落盘完整的条件行才进入 7 条件报告，包内保存的是打包时点已存在的文件。
- 包内未包含封存题文件、封存逐题行、模型权重或凭据。包清单（字节数、文件数、最大 20 文件）见交付目录外层 `PACKAGE_INVENTORY_20261216.md`。
