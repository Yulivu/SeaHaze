#!/usr/bin/env python3
"""P14b queue item 1: new 83 + existing 67 = 150 content revoke report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

METHODS = (
    ("none", "不干预"),
    ("replay-update", "重放"),
    ("CICM-extended-given", "CICM"),
    ("v-steer-given-action", "V-Steer"),
    ("old-zero-given", "我们的方法"),
    ("reminder", "系统提醒"),
    ("valid_list", "现行约定"),
)
CONTENT = {"T1", "T8"}


def load(path: Path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def load_behavior(path: Path, family: str):
    out = {}
    d = path / "behavior" / family
    if not d.exists():
        return out
    for f in sorted(d.glob("*.json")):
        if f.name == "summary.json":
            continue
        row = json.loads(f.read_bytes())
        out[(row["item_id"], row["condition"])] = row
    return out


def load_rows(path: Path, family: str):
    rows = load(path / f"rows_{family}.json", {}) or {}
    idx = {}
    for key, row in rows.items():
        if isinstance(row, dict) and "condition" in row and "item_id" in row:
            idx[(row["item_id"], row["condition"])] = row
            idx.setdefault((key.split("::")[0], row["condition"]), row)
        elif isinstance(row, dict):
            iid, _, cond = key.partition("::")
            idx[(iid, cond)] = row
    return idx


def cell(ids, source, conds):
    if not conds:
        return {"n": 0, "pass": 0, "valid": 0, "missing": len(ids)}
    vals = []
    missing = 0
    for iid in ids:
        row = source.get((iid, conds[0]))
        if row is None:
            missing += 1
            continue
        vals.append(row)
    n = len(vals)
    return {
        "n": n,
        "pass": sum(bool(r.get("gated")) for r in vals),
        "valid": sum(bool(r.get("valid", True)) for r in vals),
        "missing": missing,
    }


def fmt(c):
    if not c["n"]:
        return f"- ({c['missing']} missing)"
    s = f'{c["pass"]}/{c["n"]}'
    if c["missing"]:
        s += f" (+{c['missing']} missing)"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/diag/item1_content_revoke.md"))
    ap.add_argument("--json-out", type=Path,
                    default=Path("runs/p14b/diag/item1_content_revoke.json"))
    ap.add_argument("--old-release", type=Path,
                    default=Path("runs/p14b/core3/scale1/release_private.json"))
    ap.add_argument("--old-behavior", type=Path,
                    default=Path("runs/p14b/core3/scale1"))
    ap.add_argument("--old-prompt", type=Path,
                    default=Path("runs/p14b/content_style/core3_prompt_rescue"))
    ap.add_argument("--new-release", type=Path,
                    default=Path("runs/p14b/content_style/core3_content_extra/release_private.json"))
    ap.add_argument("--new-behavior", type=Path,
                    default=Path("runs/p14b/content_style/core3_content_extra"))
    ap.add_argument("--new-prompt", type=Path,
                    default=Path("runs/p14b/content_style/core3_extra_prompt_rescue"))
    args = ap.parse_args()

    old_rel = load(args.old_release)
    new_rel = load(args.new_release)
    old_items = {
        i["item_id"]: i for i in old_rel["items"]
        if i["operation"] == "revoke" and i["reset_type"] in CONTENT
    }
    new_items = {
        i["item_id"]: i for i in new_rel["items"]
        if i["operation"] == "revoke" and i["reset_type"] in CONTENT
    }
    all_items = {**old_items, **new_items}
    report = {"counts": {
        "new": len(new_items), "old": len(old_items), "combined": len(all_items),
        "new_by_type": {t: sum(1 for i in new_items.values() if i["reset_type"] == t)
                        for t in ("T1", "T8")},
        "old_by_type": {t: sum(1 for i in old_items.values() if i["reset_type"] == t)
                        for t in ("T1", "T8")},
    }, "tables": {}}

    lines = [
        "# 第 1 项：内容类（T1/T8）撤回题补题结果",
        "",
        "新 83 题来自 `runs/p14b/content_style/core3_content_extra`（未用过的 PIPPA 源）；"
        "既有 67 题为 core3 scale1 中 T1/T8 撤回焦点题。合计 150 题。"
        "五个方法使用给定焦点位置：none、replay-update、CICM-extended-given、"
        "v-steer-given-action、ours（撤回用 old-zero-given）；提示补救为 reminder、valid_list。"
        "通过判定均为同一 `score_reply` 的 gated 正确率。",
        "",
        f"- 新 83：T1 {report['counts']['new_by_type']['T1']}，T8 {report['counts']['new_by_type']['T8']}",
        f"- 既有 67：T1 {report['counts']['old_by_type']['T1']}，T8 {report['counts']['old_by_type']['T8']}",
        "",
    ]

    for family in ("qwen", "mistral"):
        old_beh = load_behavior(args.old_behavior, family)
        new_beh = load_behavior(args.new_behavior, family)
        old_pr = load_rows(args.old_prompt, family)
        new_pr = load_rows(args.new_prompt, family)
        src_new = {**new_beh, **new_pr}
        src_old = {**old_beh, **old_pr}
        src_all = {**src_old, **src_new}
        report["tables"][family] = {}
        lines += [f"## {family}", "",
                  "| 题集 | 题型 | 题数 | " + " | ".join(lbl for _, lbl in METHODS) + " |",
                  "|---|---|---:|" + "---:|" * len(METHODS)]
        sets = (("新 83", new_items, src_new), ("既有 67", old_items, src_old),
                ("合计 150", all_items, src_all))
        for set_name, items, source in sets:
            for type_name in ("全部", "T1", "T8"):
                ids = sorted(iid for iid, item in items.items()
                             if type_name == "全部" or item["reset_type"] == type_name)
                cells = [cell(ids, source, [cond]) for cond, _ in METHODS]
                report["tables"][family][f"{set_name}:{type_name}"] = {
                    lbl: c for (_, lbl), c in zip(METHODS, cells)
                }
                lines.append(f"| {set_name} | {type_name} | {len(ids)} | "
                             + " | ".join(fmt(c) for c in cells) + " |")
        lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stage": "p14b_item1_report", "counts": report["counts"],
                      "out": str(args.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
