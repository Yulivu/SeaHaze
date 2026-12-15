#!/usr/bin/env python3
"""Report item 8 online chain metrics and chained-position behavior."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

METHODS = (("none", "none"), ("CICM", "CICM-extended-given"), ("ours", None))
OURS = {"revoke": "old-zero-given", "revise": "v4-given"}


def load_json(path):
    return json.loads(path.read_bytes())


def chosen_link(detail):
    """Same single-link choice used by chained_positions.json and behavior."""
    links = detail.get("links") or []
    if not links:
        return None
    return max(links, key=lambda l: (l["detector_prob"], l["confidence"], l["update"]))


def chosen_stats(details):
    out = {}
    for subset in ("core3", "keep_probe", "mention_probe"):
        rows = [d for d in details if d["subset"] == subset]
        chosen = [(d, chosen_link(d)) for d in rows]
        with_link = [(d, c) for d, c in chosen if c is not None]
        out[subset] = {
            "n": len(rows),
            "with_link": len(with_link),
            "correct": sum(int(c["correct"]) for _, c in with_link),
            "wrong": sum(int(not c["correct"]) for _, c in with_link),
            "no_link": len(rows) - len(with_link),
        }
    total = {k: sum(v[k] for v in out.values()) for k in
             ("n", "with_link", "correct", "wrong", "no_link")}
    out["total"] = total
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", type=Path, default=Path("runs/p14b/online_chain/core3/report.json"))
    ap.add_argument("--details", type=Path, default=Path("runs/p14b/online_chain/core3/details_private.json"))
    ap.add_argument("--chained", type=Path, default=Path("runs/p14b/online_chain/core3/chained_positions.json"))
    ap.add_argument("--release", type=Path, default=Path("runs/p14b/online_chain/core3/behavior_release_private.json"))
    ap.add_argument("--behavior", type=Path, default=Path("runs/p14b/online_chain/core3/behavior"))
    ap.add_argument("--core3-behavior", type=Path, default=Path("runs/p14b/core3/scale1/behavior"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/diag/item8_online_chain.md"))
    ap.add_argument("--json-out", type=Path, default=Path("runs/p14b/diag/item8_online_chain.json"))
    args = ap.parse_args()
    rep = load_json(args.chain)
    details = load_json(args.details)
    chained = load_json(args.chained)
    core_details = {d["item_id"]: d for d in details if d["subset"] == "core3"}
    accepted_items = load_json(args.release)["items"] if args.release.exists() else []
    accepted_ids = {it["item_id"] for it in accepted_items}
    chosen = chosen_stats(details)
    accepted_wrong = chosen["core3"]["wrong"]
    report = {
        "chain": {k: rep[k] for k in (
            "unique_histories", "detector_keys", "locator_keys", "detector_thresholds",
            "items", "gold_correct", "wrong_links", "all_links",
            "non_gold_user_messages", "items_with_wrong_link", "unique_items",
            "unique_gold_correct", "unique_wrong_links",
            "false_positive_rate_wrong_per_non_gold_message",
            "false_positive_rate_wrong_per_link",
            "false_positive_rate_items_with_wrong_link",
            "by_subset", "by_op", "by_kind")},
        "accepted_core3_chain_links": len(accepted_ids),
        "accepted_wrong_chained_items": accepted_wrong,
        "no_link_core3_items": len(core_details) - len(accepted_ids),
        "chosen_links": chosen,
        "behavior": {},
    }
    lines = [
        "# 第 8 项：位置未知在线链路（core3 撤回/改口 + 第 4 项探针题）",
        "",
        "- 检测器/定位器：Qwen 前向；检测器阈值按 `base_id` 奇偶折外拟合； "
        "`wrong` 指链出的 (old, update) 与题目 gold (setting, update) 不一致或落在非 gold 用户消息上。",
        f"- 题记录 {rep['items']}（core3 360 + 保持 240 + 提及 161）；唯一历史 {rep['unique_histories']}；"
        f"检测器键 {rep['detector_keys']}；定位器键 {rep['locator_keys']}；"
        f"折外阈值 {rep['detector_thresholds']}。",
        "",
        "## 链路结果",
        "",
        "| 子集 | 题数 | 连对 | 错链数 | 全部链出 | 非 gold 用户消息 | 非 gold 消息误报率 | 链出误报率 | 有错链题占比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for subset, s in rep["by_subset"].items():
        lines.append(
            f"| {subset} | {s['n']} | {s['gold_correct']} | {s['wrong_links']} | "
            f"{s['all_links']} | {s['non_gold_user_messages']} | "
            f"{s['false_positive_rate_wrong_per_non_gold_message']:.4f} | "
            f"{s['false_positive_rate_wrong_per_link']:.4f} | "
            f"{s['false_positive_rate_items_with_wrong_link']:.4f} |")
    # item-level total across the three subsets
    tot = {k: sum(s[k] for s in rep["by_subset"].values()) for k in
           ("n", "gold_correct", "wrong_links", "all_links",
            "non_gold_user_messages", "items_with_wrong_link")}
    lines.append(
        f"| 合计 | {tot['n']} | {tot['gold_correct']} | {tot['wrong_links']} | "
        f"{tot['all_links']} | {tot['non_gold_user_messages']} | "
        f"{tot['wrong_links'] / tot['non_gold_user_messages']:.4f} | "
        f"{tot['wrong_links'] / tot['all_links']:.4f} | "
        f"{tot['items_with_wrong_link'] / tot['n']:.4f} |")
    lines += [
        "",
        f"- 唯一真实历史：任一正确链出现 {rep['unique_gold_correct']}/{rep['unique_items']}；"
        f"该口径下错链 {rep['unique_wrong_links']}。",
        "",
        "### 实际用于行为的最高置信链",
        "",
        "| 子集 | 有链出 | 链对 | 链错 | 无链出 | 链错/有链出 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in ("core3", "keep_probe", "mention_probe", "total"):
        st = chosen[key]
        lines.append(
            f"| {key} | {st['with_link']} | {st['correct']} | {st['wrong']} | "
            f"{st['no_link']} | {(st['wrong'] / st['with_link'] if st['with_link'] else 0.0):.4f} |")
    lines += [
        "",
        "| 操作 | 题数 | 连对 | 错链数 |",
        "|---|---:|---:|---:|",
    ]
    for op, s in sorted(rep["by_op"].items()):
        lines.append(f"| {op} | {s['n']} | {s['gold_correct']} | {s['wrong_links']} |")
    lines += [
        "",
        "| 链出消息类型 | 链出数 | 错链数 |",
        "|---|---:|---:|",
    ]
    for kind, s in sorted(rep["by_kind"].items()):
        lines.append(f"| {kind} | {s['links']} | {s['wrong']} |")
    lines += [
        "",
        f"可链出位置并进入行为评测的 core3 题数：{len(accepted_ids)}/360"
        f"（采用最高置信链：位置正确 {len(accepted_ids) - accepted_wrong} 题、位置错误 {accepted_wrong} 题；"
        f"{len(core_details) - len(accepted_ids)} 题无链出位置，不伪造给定位置）。"
        "`none` 不使用位置，复用同一批题在 core3 既有 `none` 行。",
        "",
        "## 链出位置跑 none / CICM / ours",
        "",
    ]
    for fam in ("qwen", "mistral"):
        lines += [f"### {fam}", "", "| 操作 | 方法 | 正确/总数 | 有效/总数 |", "|---|---|---:|---:|"]
        for op in ("revoke", "revise"):
            items = [it for it in accepted_items if it["operation"] == op]
            for label, fixed_cond in METHODS:
                cond = OURS[op] if fixed_cond is None else fixed_cond
                n = passed = valid = 0
                for it in items:
                    # none is position-independent; reuse existing core3 none.
                    if label == "none":
                        p = args.core3_behavior / fam / f'{it["item_id"]}__none.json'
                    else:
                        p = args.behavior / fam / f'{it["item_id"]}__{cond}.json'
                    if not p.exists():
                        continue
                    row = load_json(p)
                    n += 1
                    passed += int(row["gated"])
                    valid += int(row["valid"])
                report["behavior"][f"{fam}:{op}:{label}"] = {
                    "n": n, "pass": passed, "valid": valid}
                if n:
                    lines.append(f"| {op} | {label} | {passed}/{n} | {valid}/{n} |")
        lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stage": "item8_report", "accepted": len(accepted_ids),
                      "core3_gold_correct": rep["by_subset"].get("core3", {}).get("gold_correct", 0),
                      "groups": len(report["behavior"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
