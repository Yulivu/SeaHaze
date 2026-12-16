#!/usr/bin/env python3
"""Task 3 one-shot evaluation: aggregate-only report with source-cluster CIs.

Scope: 2077 new changed items + 1383 new-history keep probes, Qwen and Mistral,
seven conditions: none, replay, reminder, cicm_top1, cicm_spread, ours_top1,
ours_spread (v1-maxnorm).  Reports by content/way, revoke/revise, R=1/4/8 and
keep probes; all intervals are 95% percentile intervals from 2000 bootstrap
resamples clustered by source dialog ``base_id``.  Never prints question,
reply, or item-level text; only aggregate counts/rates/intervals.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.dev3v2.p14b_expand_eval_common import (
    ALL_CONDITIONS, ATTENTION_CONDITIONS, CONTENT_TYPES, TIERS,
    load_eval_items, score_reply_row, select_eval_items,
)

FAMS = ("qwen", "mistral")
CLASS_OPS = ("content_revoke", "content_revise", "way_revoke", "way_revise")
PAIRS = (
    ("ours_spread", "none"),
    ("ours_spread", "cicm_spread"),
    ("ours_spread", "cicm_top1"),
    ("ours_spread", "ours_top1"),
    ("ours_spread", "reminder"),
    ("cicm_spread", "none"),
    ("cicm_spread", "cicm_top1"),
    ("ours_top1", "none"),
    ("ours_top1", "cicm_top1"),
    ("reminder", "none"),
    ("replay", "none"),
)
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261212


def load_rows(path):
    if not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_bytes())
    if not isinstance(data, dict):
        return {}
    out = {}
    for value in data.values():
        if isinstance(value, dict) and "item_id" in value:
            out[value["item_id"]] = value
    return out


def class_op(reset_type, operation):
    cls = "content" if reset_type in CONTENT_TYPES else "way"
    return f"{cls}_{operation}"


def r_label(r_count):
    return f"R{int(r_count)}"


def ci_text(point_pct, ci):
    if point_pct is None or ci is None:
        return "—"
    return f"{point_pct:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def analyze(args):
    root = args.root
    items = load_eval_items(root / args.release, root / args.probes, root / args.details)
    items = select_eval_items(items, args.tier)
    changed = [it for it in items if it["scope"] == "changed"]
    keep = [it for it in items if it["scope"] == "keep_probe"]
    meta_by_id = {it["item_id"]: it for it in items}

    rows = {}
    score_cache = {}
    mismatches = 0
    coverage = {}
    for fam in FAMS:
        for cond in ALL_CONDITIONS:
            sub = "prompt" if cond in args.prompt_conditions else "attention"
            path = root / args.eval_out / sub / fam / f"rows_{cond}.json"
            got = load_rows(path)
            rows[(fam, cond)] = got
            expected_ids = [it["item_id"] for it in items
                            if not (cond in ATTENTION_CONDITIONS
                                    and it["chain_status"] == "no_chain")]
            missing = [iid for iid in expected_ids if iid not in got]
            nonfallback_missing = [iid for iid in missing
                                   if not (cond in ATTENTION_CONDITIONS
                                           and meta_by_id[iid]["chain_status"] == "no_chain")]
            if nonfallback_missing:
                raise RuntimeError(
                    f"missing rows: {fam}/{cond} nonfallback={len(nonfallback_missing)}")
            coverage[f"{fam}:{cond}"] = {
                "rows": sum(1 for iid in got if iid in meta_by_id),
                "expected_generated": len(expected_ids),
                "no_chain_fallback": sum(
                    1 for it in items if it["chain_status"] == "no_chain"
                    and cond in ATTENTION_CONDITIONS),
                "missing_nonfallback": len(nonfallback_missing),
            }
            for iid, row in got.items():
                item = meta_by_id.get(iid)
                if item is None:
                    continue
                reply = row.get("reply")
                if not isinstance(reply, str):
                    raise RuntimeError(f"row without reply: {fam}/{cond}")
                sc = score_reply_row(item, reply)
                if bool(sc["gated"]) != bool(row.get("gated")):
                    mismatches += 1
                score_cache[(fam, cond, iid)] = {
                    "pass": bool(sc["gated"]), "valid": bool(sc["valid"]),
                    "truncated": bool(row.get("truncated")),
                    "fallback": bool(row.get("fallback_no_chain")),
                }
        # attention no-chain items fall back to the exact none row
        none_rows = rows[(fam, "none")]
        for cond in ATTENTION_CONDITIONS:
            for it in items:
                iid = it["item_id"]
                if it["chain_status"] == "no_chain":
                    key = (fam, cond, iid)
                    if iid in none_rows and (fam, "none", iid) in score_cache:
                        score_cache[key] = {**score_cache[(fam, "none", iid)], "fallback": True}
                    else:
                        raise RuntimeError(f"missing none fallback: {fam}/{iid}")

    # Build subset membership.
    def subset_for(it, group=None, r_count=None):
        if group is not None and class_op(it["reset_type"], it["operation"]) != group:
            return False
        if r_count is not None and int(it["r_count"]) != int(r_count):
            return False
        return True

    subset_ids = {"changed_all": [it["item_id"] for it in changed]}
    for group in CLASS_OPS:
        base = [it["item_id"] for it in changed if class_op(it["reset_type"], it["operation"]) == group]
        subset_ids[f"{group}_all"] = base
        for r in (1, 4, 8):
            subset_ids[f"{group}_{r_label(r)}"] = [
                it["item_id"] for it in changed
                if class_op(it["reset_type"], it["operation"]) == group
                and int(it["r_count"]) == r]
    subset_ids["revoke_all"] = [it["item_id"] for it in changed if it["operation"] == "revoke"]
    subset_ids["revise_all"] = [it["item_id"] for it in changed if it["operation"] == "revise"]
    for r in (1, 4, 8):
        subset_ids[f"revoke_{r_label(r)}"] = [
            it["item_id"] for it in changed
            if it["operation"] == "revoke" and int(it["r_count"]) == r]
        subset_ids[f"revise_{r_label(r)}"] = [
            it["item_id"] for it in changed
            if it["operation"] == "revise" and int(it["r_count"]) == r]
        subset_ids[f"changed_all_{r_label(r)}"] = [
            it["item_id"] for it in changed if int(it["r_count"]) == r]
    subset_ids["keep_all"] = [it["item_id"] for it in keep]
    for r in (1, 4, 8):
        subset_ids[f"keep_all_{r_label(r)}"] = [
            it["item_id"] for it in keep if int(it["r_count"]) == r]
    for group in CLASS_OPS:
        base = [it["item_id"] for it in keep if class_op(it["reset_type"], it["operation"]) == group]
        subset_ids[f"keep_{group}_all"] = base
        for r in (1, 4, 8):
            subset_ids[f"keep_{group}_{r_label(r)}"] = [
                it["item_id"] for it in keep
                if class_op(it["reset_type"], it["operation"]) == group
                and int(it["r_count"]) == r]
    subset_order = list(subset_ids)

    # Point estimates + clustered bootstrap.
    point = {}
    boot_rates = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    cond_index = {c: i for i, c in enumerate(ALL_CONDITIONS)}
    for subset_name in subset_order:
        ids = subset_ids[subset_name]
        point[subset_name] = {"n": len(ids), "by_model": {}}
        if not ids:
            continue
        base_ids = sorted({meta_by_id[iid]["base_id"] for iid in ids})
        base_index = {b: i for i, b in enumerate(base_ids)}
        by_base = {fam: {cond: np.zeros(len(base_ids), dtype=np.int64)
                         for cond in ALL_CONDITIONS} for fam in FAMS}
        total_by_base = np.zeros(len(base_ids), dtype=np.int64)
        for iid in ids:
            b = base_index[meta_by_id[iid]["base_id"]]
            total_by_base[b] += 1
            for fam in FAMS:
                for cond in ALL_CONDITIONS:
                    cell = score_cache[(fam, cond, iid)]
                    by_base[fam][cond][b] += int(cell["pass"])
        for fam in FAMS:
            fam_out = {}
            for cond in ALL_CONDITIONS:
                n = len(ids)
                passed = int(by_base[fam][cond].sum())
                valid = sum(int(score_cache[(fam, cond, iid)]["valid"]) for iid in ids)
                truncated = sum(int(score_cache[(fam, cond, iid)]["truncated"]) for iid in ids)
                fallback = sum(int(score_cache[(fam, cond, iid)]["fallback"]) for iid in ids)
                fam_out[cond] = {
                    "n": n, "pass": passed,
                    "rate_pct": 100.0 * passed / n,
                    "valid": valid, "truncated": truncated,
                    "fallback_no_chain": fallback,
                    "ci95_pct": None,
                }
            point[subset_name]["by_model"][fam] = fam_out
        point[subset_name]["n_sources"] = len(base_ids)
        # bootstrap in chunks; same source resamples for both families
        pass_mats = {
            fam: np.stack([by_base[fam][cond] for cond in ALL_CONDITIONS], axis=1)
            for fam in FAMS
        }
        fam_samples = {fam: [] for fam in FAMS}
        chunk = 200
        for start in range(0, BOOTSTRAP_REPS, chunk):
            size = min(chunk, BOOTSTRAP_REPS - start)
            idx = rng.integers(0, len(base_ids), size=(size, len(base_ids)))
            denom = total_by_base[idx].sum(axis=1).astype(np.float64)
            for fam in FAMS:
                sums = pass_mats[fam][idx].sum(axis=1).astype(np.float64)
                fam_samples[fam].append(100.0 * sums / denom[:, None])
        for fam in FAMS:
            samples = np.concatenate(fam_samples[fam], axis=0)  # (B, C)
            boot_rates[(subset_name, fam)] = samples
            for cond in ALL_CONDITIONS:
                lo, hi = np.percentile(samples[:, cond_index[cond]], [2.5, 97.5])
                point[subset_name]["by_model"][fam][cond]["ci95_pct"] = [float(lo), float(hi)]
            diffs = {}
            for a, b in PAIRS:
                d = samples[:, cond_index[a]] - samples[:, cond_index[b]]
                lo, hi = np.percentile(d, [2.5, 97.5])
                pa = point[subset_name]["by_model"][fam][a]["rate_pct"]
                pb = point[subset_name]["by_model"][fam][b]["rate_pct"]
                diffs[f"{a}-{b}"] = {
                    "diff_pp": pa - pb,
                    "ci95_pp": [float(lo), float(hi)],
                }
            point[subset_name]["by_model"][fam]["diffs"] = diffs

    # k distribution metadata
    k_changed = Counter(len(it["candidate_links"]) for it in changed)
    k_linked = Counter(len(it["candidate_links"]) for it in changed if it["candidate_links"])
    chain_report_path = root / args.chain_report
    chain_report = (json.loads(chain_report_path.read_bytes())
                    if chain_report_path.exists() else {})

    report = {
        "stage": "expand_eval_report",
        "tier": args.tier,
        "scope": {
            "changed": len(changed), "keep_probe": len(keep), "total_rows": len(items),
            "changed_distinct_sources": len({it["base_id"] for it in changed}),
            "keep_distinct_sources": len({it["base_id"] for it in keep}),
            "changed_by_class_op": dict(sorted(Counter(
                class_op(it["reset_type"], it["operation"]) for it in changed).items())),
            "keep_by_class_op": dict(sorted(Counter(
                class_op(it["reset_type"], it["operation"]) for it in keep).items())),
            "keep_by_sibling_type": dict(sorted(Counter(
                it.get("sibling_reset_type") for it in keep).items())),
            "changed_chain_status": dict(sorted(Counter(
                it["chain_status"] for it in changed).items())),
            "keep_chain_status": dict(sorted(Counter(
                it["chain_status"] for it in keep).items())),
        },
        "chain": chain_report,
        "candidate_k_distribution": {
            "changed_all": dict(sorted(k_changed.items())),
            "changed_linked": dict(sorted(k_linked.items())),
            "keep_linked": dict(sorted(Counter(
                len(it["candidate_links"]) for it in keep if it["candidate_links"]).items())),
        },
        "subsets": point,
        "coverage": coverage,
        "score_mismatch_with_saved_rows": mismatches,
        "bootstrap": {"reps": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED,
                      "cluster": "base_id (source dialog)",
                      "interval": "95% percentile"},
    }
    return report


def write_markdown(report, path):
    sc = report["scope"]
    chain = report.get("chain") or {}
    subs = report["subsets"]
    kd = report["candidate_k_distribution"]
    lines = [
        "# Task 3 新题一次性评估：七条件（Qwen / Mistral）", "",
        f'- 优先级档位：`{report.get("tier", "all")}`（a=内容撤回，b=keep600，c=内容改口，d=方式类，all=全部）。',
        f'- 同一批行一次性评估（无调参、无变体搜索）：新增改口/撤回 {sc["changed"]} 题 + 新增历史保持探针 '
        f'{sc["keep_probe"]} 题，共 {sc["total_rows"]} 行 × 2 模型 × 7 条件。',
        f'- 范围：改口/撤回源对话 {sc["changed_distinct_sources"]} 个；保持探针源对话 '
        f'{sc["keep_distinct_sources"]} 个；保持探针只存在于 R4/R8。',
        "- 条件：`none`（不干预）、`replay`（链出位置重放）、`reminder`（链出位置系统提醒）、"
        "`cicm_top1`、`cicm_spread`、`ours_top1`、`ours_spread`（v1-maxnorm）。",
        "- 无链出按不干预 `none` 行计（与 item-8/Task-2 端到端口径一致）；gold 位置只用于事后统计链对/链错。",
        "- 通过数均为当前 `score_reply` 的 gated_correct；无效回复照实计入分母。", "",
        "## 方法：候选、权重与 CICM 摊开", "",
        "**v1-maxnorm（ours_spread）**：对每行取在线链经冻结 Qwen 检测器阈值触发、且通过有效性检查"
        "（`0 <= old < update < probe`，old/update 均为 user 消息）的**全部候选**，不截断为 top-1；"
        "候选 k 分布为 " +
        "、".join(f"{k}:{v}" for k, v in kd.get("changed_all", {}).items()) +
        "（有链题目： " +
        "、".join(f"{k}:{v}" for k, v in kd.get("changed_linked", {}).items()) +
        "；k=0 为无链，按 `none` 处理）。每个候选的权重为 `w_l = confidence_l / max_j confidence_j`"
        "（confidence 为 list-locator 非 none 概率 `1 - p_none`；最高置信候选权重 1，其余按比例小于 1）。"
        "撤回时按候选 `old` action span 移除比例 `w_l` 的注意力（同一 old span 取最大权重），"
        "并把移除量按比例重分配到所有非 old/非 new token；改口时对每个候选按权重 `w_l` 做版本替换混合"
        "（单链版本替换参数 r=exp(4), g=16，按权重从高到低依次叠加）。**CICM 摊开（cicm_spread）使用与 "
        "v1-maxnorm 完全相同的候选集合和完全相同的 maxnorm 权重 `w_l`**：对每个候选按其 CICM 扩展头偏置"
        "（multiplier=8、全部 full layers 全部注意力头；beta 由当前 update 与旧 action 的 logit 差计算）"
        "乘以同一个 `w_l` 后，累加到 update span 并从 old action span 减去；无链同样不干预。"
        "`ours_top1` / `cicm_top1` 只取 top-1（按 detector_prob、confidence、update 取最大，和 Task 2 一致）。", "",
        "## 链状态与覆盖", "",
        f'- 新题在线链（冻结 core3 折外阈值）：有链 {chain.get("with_chosen_link", "?")} / '
        f'{chain.get("items", sc["changed"])}，无链 {chain.get("no_chosen_link", "?")}；'
        f'gold 位置链对 {chain.get("gold_correct", "?")}，错链 {chain.get("wrong_links", "?")}；'
        f'链对/链错/无链：' +
        ", ".join(f"{k} {v}" for k, v in sc["changed_chain_status"].items()) + "。",
        f'- 保持探针链状态：' +
        ", ".join(f"{k} {v}" for k, v in sc["keep_chain_status"].items()) + "。",
        "- 覆盖与缺失（应为 0）：" +
        ", ".join(f'{k}: rows={v["rows"]}/expected={v["expected_generated"]}/missing={v["missing_nonfallback"]}'
                  for k, v in report["coverage"].items()) + "。",
        f'- 报告重算与落盘 gated 不一致数：{report["score_mismatch_with_saved_rows"]}。', "",
        "## 主表：通过数（pass/n）", "",
        "| 模型 | 条件 | 内容撤回 | 内容改口 | 方式撤回 | 方式改口 | 全部撤回 | 全部改口 | 全部改口+撤回 | 保持探针 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def cell(subset, fam, cond):
        s = subs[subset]
        if not s["n"]:
            return "0/0"
        r = s["by_model"][fam][cond]
        return f'{r["pass"]}/{r["n"]}'

    for fam in FAMS:
        for cond in ALL_CONDITIONS:
            lines.append(
                f'| {fam} | {cond} | ' + " | ".join(
                    cell(name, fam, cond) for name in (
                        "content_revoke_all", "content_revise_all",
                        "way_revoke_all", "way_revise_all",
                        "revoke_all", "revise_all", "changed_all", "keep_all")) + " |")
    lines += ["", "## 分组 95% CI（按源对话 `base_id` 聚类重抽样 2000 次；单元格 = 通过率% [95% CI]）", ""]
    group_cols = ("content_revoke_all", "content_revise_all", "way_revoke_all",
                  "way_revise_all", "revoke_all", "revise_all", "changed_all", "keep_all")
    headers = ("内容撤回", "内容改口", "方式撤回", "方式改口", "全部撤回",
               "全部改口", "全部改口+撤回", "保持探针")
    lines += ["| 模型 | 条件 | " + " | ".join(headers) + " |",
              "|---|---|" + "---|" * len(headers)]
    for fam in FAMS:
        for cond in ALL_CONDITIONS:
            cols = []
            for name in group_cols:
                r = subs[name]["by_model"][fam][cond]
                cols.append(ci_text(r["rate_pct"], r["ci95_pct"]))
            lines.append(f"| {fam} | {cond} | " + " | ".join(cols) + " |")
    lines += ["", "## 全部撤回/全部改口按 R=1/4/8 与类别（每格 = pass/n；完整率与 95% CI 见 JSON）", ""]
    for group in ("revoke", "revise", "changed_all"):
        title = {"revoke": "全部撤回", "revise": "全部改口", "changed_all": "全部改口+撤回"}[group]
        lines += [f"### {title}", "",
                  "| 模型 | 条件 | R1 | R4 | R8 | 全 |",
                  "|---|---|---:|---:|---:|---:|"]
        all_name = group if group == "changed_all" else f"{group}_all"
        for fam in FAMS:
            for cond in ALL_CONDITIONS:
                cols = [cell(f"{group}_{r}", fam, cond) for r in ("R1", "R4", "R8")]
                cols.append(cell(all_name, fam, cond))
                lines.append(f"| {fam} | {cond} | " + " | ".join(cols) + " |")
        lines.append("")
    for group in CLASS_OPS:
        lines += [f"### {group}", "",
                  "| 模型 | 条件 | R1 | R4 | R8 | 全 |",
                  "|---|---|---:|---:|---:|---:|"]
        all_name = group if group == "changed_all" else f"{group}_all"
        for fam in FAMS:
            for cond in ALL_CONDITIONS:
                cols = [cell(f"{group}_{r}", fam, cond) for r in ("R1", "R4", "R8")]
                cols.append(cell(all_name, fam, cond))
                lines.append(f"| {fam} | {cond} | " + " | ".join(cols) + " |")
        lines.append("")
    lines += ["## 分组 95% CI 明细（通过率% [95% CI]；含 R 拆分）", ""]
    for group in ("revoke", "revise"):
        lines += [f"### {group}", "",
                  "| 模型 | 条件 | R1 | R4 | R8 | 全 |",
                  "|---|---|---|---|---|---|"]
        for fam in FAMS:
            for cond in ALL_CONDITIONS:
                cols = []
                for name in (f"{group}_R1", f"{group}_R4", f"{group}_R8", f"{group}_all"):
                    s = subs[name]
                    if not s["n"]:
                        cols.append("—")
                    else:
                        r = s["by_model"][fam][cond]
                        cols.append(ci_text(r["rate_pct"], r["ci95_pct"]))
                lines.append(f"| {fam} | {cond} | " + " | ".join(cols) + " |")
        lines.append("")
    for group in CLASS_OPS:
        lines += [f"### {group}", "",
                  "| 模型 | 条件 | R1 | R4 | R8 | 全 |",
                  "|---|---|---|---|---|---|"]
        for fam in FAMS:
            for cond in ALL_CONDITIONS:
                cols = []
                for name in (f"{group}_R1", f"{group}_R4", f"{group}_R8", f"{group}_all"):
                    s = subs[name]
                    if not s["n"]:
                        cols.append("—")
                    else:
                        r = s["by_model"][fam][cond]
                        cols.append(ci_text(r["rate_pct"], r["ci95_pct"]))
                lines.append(f"| {fam} | {cond} | " + " | ".join(cols) + " |")
        lines.append("")
    lines += ["## 保持探针（新历史；R4/R8）", "",
              "| 模型 | 条件 | 全部 | 内容撤回 | 内容改口 | 方式撤回 | 方式改口 | R4 | R8 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for fam in FAMS:
        for cond in ALL_CONDITIONS:
            def kc(name):
                s = subs[name]
                if not s["n"]:
                    return "—"
                r = s["by_model"][fam][cond]
                return f'{r["pass"]}/{r["n"]} [{r["rate_pct"]:.2f}% CI {r["ci95_pct"][0]:.2f}–{r["ci95_pct"][1]:.2f}]'
            cols = [kc(name) for name in (
                "keep_all", "keep_content_revoke_all", "keep_content_revise_all",
                "keep_way_revoke_all", "keep_way_revise_all",
                "keep_all_R4", "keep_all_R8")]
            lines.append(f"| {fam} | {cond} | " + " | ".join(cols) + " |")
    lines += ["", "## 关键配对增益（百分点，源对话聚类 95% CI）", "",
              "| 模型 | 对比 | 内容撤回 | 内容改口 | 方式撤回 | 方式改口 | 全部撤回 | 全部改口 | 全部改口+撤回 | 保持探针 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fam in FAMS:
        for a, b in PAIRS:
            cols = []
            for name in group_cols:
                if not subs[name]["n"]:
                    cols.append("—")
                    continue
                d = subs[name]["by_model"][fam]["diffs"][f"{a}-{b}"]
                cols.append(f'{d["diff_pp"]:+.2f} [{d["ci95_pp"][0]:+.2f}, {d["ci95_pp"][1]:+.2f}]')
            lines.append(f"| {fam} | {a} − {b} | " + " | ".join(cols) + " |")
    lines.append("")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--release", type=Path,
                    default=Path("runs/p14b/expand/release_new_private.json"))
    ap.add_argument("--probes", type=Path,
                    default=Path("runs/p14b/expand/probes/keep_probes_private.json"))
    ap.add_argument("--details", type=Path,
                    default=Path("runs/p14b/expand/online_chain/details_private.json"))
    ap.add_argument("--chain-report", type=Path,
                    default=Path("runs/p14b/expand/online_chain/report.json"))
    ap.add_argument("--eval-out", type=Path, default=Path("runs/p14b/expand/eval_new"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/expand/eval_new/report"))
    ap.add_argument("--prompt-conditions", default="none,replay,reminder")
    ap.add_argument("--tier", choices=TIERS, default="all")
    args = ap.parse_args()
    args.prompt_conditions = tuple(x.strip() for x in args.prompt_conditions.split(","))
    report = analyze(args)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    write_markdown(report, args.out / "REPORT.md")
    print(json.dumps({"stage": "expand_eval_report", "tier": report["tier"],
                      "scope": report["scope"],
                      "bootstrap": report["bootstrap"],
                      "score_mismatch": report["score_mismatch_with_saved_rows"]},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
