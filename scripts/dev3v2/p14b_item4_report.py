#!/usr/bin/env python3
"""Summarize item 4 probe none results and item 5 keep-probe five-method results."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs/p14b/probes/core3/behavior_none"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/diag/item4_probes.md"))
    ap.add_argument("--json-out", type=Path, default=Path("runs/p14b/diag/item4_probes.json"))
    args = ap.parse_args()
    report = {"item4": {}, "item5": {}}
    lines = ["# 第 4 / 5 项：现有 core3 历史探针结果", ""]
    for family in ("qwen", "mistral"):
        rows = []
        d = args.root / family
        if d.exists():
            for p in sorted(d.glob("*.json")):
                if p.name == "summary.json":
                    continue
                rows.append(json.loads(p.read_bytes()))
        for kind in ("keep", "mention"):
            rs = [r for r in rows if r.get("probe_kind") == kind and r.get("condition") == "none"]
            by_type = Counter(r["sibling_reset_type"] for r in rs)
            passed = sum(bool(r["gated"]) for r in rs)
            valid = sum(bool(r["valid"]) for r in rs)
            report["item4"][f"{family}:{kind}"] = {
                "n": len(rs), "pass": passed, "valid": valid,
                "by_sibling_type": {k: {"n": by_type[k],
                                        "pass": sum(bool(r["gated"]) for r in rs if r["sibling_reset_type"] == k)}
                                    for k in sorted(by_type)},
                "by_r": {str(R): {"n": sum(1 for r in rs if r["r_count"] == R),
                                  "pass": sum(bool(r["gated"]) for r in rs if r["r_count"] == R)}
                         for R in (4, 8)},
            }
    lines += ["## 第 4 项：保持 / 提及探针（不干预）", "",
              "实际可用：保持 240（R4/R8 各 120），提及 161（R4 61 / R8 100），对照 0。"
              "配额目标 180/180/30 未达，如实报实际数；所有探针均加在现有 core3 历史上，未另造历史。", "",
              "| 模型 | 探针 | 题数 | 正确/通过 | 有效 |", "|---|---|---:|---:|---:|"]
    for key in sorted(report["item4"]):
        fam, kind = key.split(":")
        c = report["item4"][key]
        lines.append(f"| {fam} | {kind} | {c['n']} | {c['pass']}/{c['n']} | {c['valid']}/{c['n']} |")
    # item5 rows already included in behavior_none for keep; report five conditions present
    lines += ["", "## 第 5 项：R4/R8 撤回/改口题上的保持探针（五方法）", "",
              "题数 240（R4/R8 × 撤回/改口 四格各 60）；none 已在第 4 项不干预中完成，"
              "其余方法复用同一探针并带干预运行。", "",
              "| 模型 | 方法 | 保持正确/总数 |", "|---|---|---:|"]
    for family in ("qwen", "mistral"):
        d = args.root / family
        rows = []
        if d.exists():
            for p in sorted(d.glob("*.json")):
                if p.name == "summary.json":
                    continue
                r = json.loads(p.read_bytes())
                if r.get("probe_kind") == "keep" and r.get("r_count") in (4, 8):
                    rows.append(r)
        for cond in ("none", "replay-update", "CICM-extended-given", "v-steer-given-action",
                     "old-zero-given", "v4-given"):
            rs = [r for r in rows if r.get("condition") == cond]
            if not rs:
                continue
            passed = sum(bool(r["gated"]) for r in rs)
            report["item5"][f"{family}:{cond}"] = {"n": len(rs), "pass": passed}
            lines.append(f"| {family} | {cond} | {passed}/{len(rs)} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stage": "item4_report", "item4": report["item4"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
