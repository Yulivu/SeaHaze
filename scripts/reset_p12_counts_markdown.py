#!/usr/bin/env python3
"""Render aggregate-only tables from a completed conditional P12 report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def render(report, timestamp):
    if (report.get("stage") != "p12_uniqueness" or report.get("complete") is not True
            or report.get("protocol") != "conditional_third_correctness_split"):
        raise ValueError("completed conditional P12 report required")
    families = ("qwen", "gemma", "llama")
    lines = [f"# P12 计数表（{timestamp} Asia/Shanghai）", "",
             "| 自检 | 正确/已判 | 格式无效/已判 |", "|---|---:|---:|"]
    sample = report["selfcheck"]
    for family in families:
        v = sample["judges"][family]
        lines.append(f"| {family} | {v['correct']}/{v['judged']} | {v['invalid']}/{v['judged']} |")
    lines.append(f"| 多数正确 | {sample['majority_correct']}/{sample['events']} | — |")
    lines += ["", "| 过滤 | 矩阵合规 | 唯一或不适用 | 非唯一 | 不适用 |",
              "|---|---:|---:|---:|---:|"]
    for dataset, value in report["filter_counts"].items():
        lines.append(f"| {dataset} | {value['design_valid']} | {value['unique']} | {value['nonunique']} | "
                     f"{value['unique_not_applicable']} |")
    lines += ["", "第三判官仅覆盖前两家恰有一家选对的事件；第三判官分母为实际判查数，不能当作全体比例。",
              "", "## L × R 和类型", "",
              "| 集合/分组 | 更新数 | 更新选对 Q/G/L | 多数选对 | 更新选0 Q/G/L | 提及数 | 提及选0 Q/G/L | 多数选0 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, group in report["vote_tables"]["groups"].items():
        changed, mention = group["changed_per_judge"], group["mention_per_judge"]
        def ratios(data, field):
            return " · ".join(f"{data[f][field]}/{data[f]['judged']}" for f in families)
        lines.append(f"| {key.replace('|', ' / ')} | {group['changed_n']} | {ratios(changed, 'correct')} | "
                     f"{group['changed_majority']} | {ratios(changed, 'zero')} | {group['mention_n']} | "
                     f"{ratios(mention, 'zero')} | {group['mention_majority']} |")
    lines += ["", "## 多数误选：真值类型 × 误选类型", ""]
    confusion = report["vote_tables"]["confusion"]
    types = ("T1", "T2", "T3", "T4", "T5", "T6", "T8", "unknown", "none")
    for dataset in ("dev", "core"):
        lines += [f"### {dataset}", "", "| 真值/误选 | " + " | ".join(types) + " |",
                  "|---|" + "---:|" * len(types)]
        for actual in types[:-2]:
            values = [str(confusion.get(f"{dataset}|{actual}|{chosen}", 0)) for chosen in types]
            lines.append(f"| {actual} | " + " | ".join(values) + " |")
        lines.append("")
    lines += ["## 历史 dev 保存回复：矩阵合规且去同值", "",
              "| 条件 | 唯一性过滤前：更新 | 前：保持 | 过滤后：更新 | 后：保持 |",
              "|---|---:|---:|---:|---:|"]
    scores = report["saved_results"]
    prefix = "dev|main|design_and_distinct|"
    conditions = sorted(key.removeprefix(prefix) for key in scores if key.startswith(prefix))
    if not conditions:
        raise ValueError("historical dev tables are missing")
    for condition in conditions:
        before = scores[prefix + condition]
        after = scores[f"dev|main|design_distinct_and_unique|{condition}"]
        lines.append(f"| {condition} | {before['changed_correct']}/{before['changed_n']} | "
                     f"{before['keep_correct']}/{before['keep_n']} | {after['changed_correct']}/{after['changed_n']} | "
                     f"{after['keep_correct']}/{after['keep_n']} |")
    lines += ["", "历史回复上限为 48 token；不等同于新的 256/64-token 主表。",
              "新核心集条件判官检查链未完成，不能凭此报告放行。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    content = render(report, timestamp)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(content)
    print(json.dumps({"events": report["events"], "third_judged": report["third_judged"],
                      "groups": len(report["vote_tables"]["groups"])}), flush=True)


if __name__ == "__main__":
    main()
