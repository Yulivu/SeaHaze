# 第 3 项：Gemma-4-31B 内容类撤回（CICM 与我们的方法）

- 题集：内容类撤回 150（既有 67 + 新补 83），与第 1 项同题集。
- 后端：`scripts/dev3v2/p14b_gemma_content.py` 自定义 Gemma 给定位置后端；单题双方法真实冒烟通过（1/1 各）。
- 全量 150×2 完成（`runs/p14b/content_style/gemma_content_methods/`）。

| 方法 | 总题数 | gated 正确 | 有效 |
|---|---:|---:|---:|
| CICM-extended-given | 150 | **125/150** | 140/150 |
| old-zero-given（ours） | 150 | **121/150** | 122/150 |
