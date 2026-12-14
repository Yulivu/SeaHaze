#!/usr/bin/env python3
"""Summarise core3 behavior rows into the five-method x two-model x R table."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

METHODS = ("none", "replay-update", "CICM-extended-given", "v-steer-given-action", "ours")
LABEL = {"none": "none", "replay-update": "replay", "CICM-extended-given": "CICM",
         "v-steer-given-action": "V-Steer", "ours": "我们的方法"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = {}
    missing_oldzero = set()
    for family in ("qwen", "mistral"):
        d = args.run / "behavior" / family
        rows = {}
        for path in d.glob("*.json"):
            if path.name == "summary.json":
                continue
            row = json.loads(path.read_bytes())
            rows[(row["item_id"], row["condition"])] = row
        data[family] = rows
    items = {}
    for family in ("qwen", "mistral"):
        for (item_id, cond), row in data[family].items():
            items.setdefault(item_id, row)

    def pick(family, item_id, op, method):
        rows = data[family]
        if method == "ours":
            if op == "revoke":
                old = rows.get((item_id, "old-zero-given"))
                if old is not None:
                    return old
                missing_oldzero.add(family)
            return rows.get((item_id, "v4-given"))
        return rows.get((item_id, method))

    report = {"cells": {}, "missing_oldzero": []}
    lines = ["# core3 主表（五方法 × 两模型 × R=1/4/8 × 撤回/改口）", "",
             "撤回格“我们的方法”= §1 选定的只降旧动作（old-zero-given）；"
             "改口格“我们的方法”= v4-given。每格目标 60 题。", "",
             "| 方法 | 模型 | R | 撤回 对/总 | 改口 对/总 |", "|---|---|---|---:|---:|"]
    totals = defaultdict(lambda: [0, 0, 0, 0])
    for method in METHODS:
        for family in ("qwen", "mistral"):
            for r in (1, 4, 8):
                cells = []
                for op in ("revoke", "revise"):
                    p = n = invalid = 0
                    for item_id, it in items.items():
                        if it["r_count"] != r or it["operation"] != op:
                            continue
                        row = pick(family, item_id, op, method)
                        if row is None:
                            continue
                        p += int(row.get("gated", False))
                        n += 1
                        invalid += int(not row.get("valid", False))
                    cells.append((p, n, invalid))
                    t = totals[(method, family)]
                    t[0 if op == "revoke" else 1] += p
                    t[2 if op == "revoke" else 3] += n
                    report["cells"][f"{method}:{family}:R{r}:{op}"] = {
                        "pass": p, "n": n, "invalid": invalid}
                rv, rs = cells
                lines.append(f"| {LABEL[method]} | {family} | {r} | "
                             f"{rv[0]}/{rv[1]} | {rs[0]}/{rs[1]} |")
    lines += ["", "## 合计（跨 R=1/4/8）", "",
              "| 方法 | 模型 | 撤回 对/总 | 改口 对/总 | 合计 对/总 |", "|---|---|---:|---:|---:|"]
    for method in METHODS:
        for family in ("qwen", "mistral"):
            t = totals[(method, family)]
            lines.append(f"| {LABEL[method]} | {family} | {t[0]}/{t[2]} | {t[1]}/{t[3]} | "
                         f"{t[0]+t[1]}/{t[2]+t[3]} |")
    report["missing_oldzero"] = sorted(missing_oldzero)
    if missing_oldzero:
        lines += ["", f"注意：以下模型缺少 old-zero-given 回填，撤回格暂用 v4-given：{sorted(missing_oldzero)}"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "core3_table.md").write_text("\n".join(lines) + "\n")
    (args.out / "core3_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"cells": len(report["cells"]), "missing_oldzero": report["missing_oldzero"]}))


if __name__ == "__main__":
    main()
