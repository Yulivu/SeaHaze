#!/usr/bin/env python3
"""Summarise extra item 1: existing given-position rows + prompt rescue rows."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

EXTRACT_NAMES = {
    "qwen": ("none", "replay-update", "v4-given", "v-steer-given-action",
             "CICM-extended-given"),
    "mistral": ("none", "v4-given", "v-steer-given-whole", "CICM-extended-given"),
}
COLUMNS = ("none", "replay", "reminder", "valid_list", "CICM", "V-Steer", "ours")


def load_extract(extract, family):
    base = extract / "runs/p13"
    dirs = ([base / "dev3_complete_e9e0755_run" / d
             for d in ("given_gpu0", "given_gpu1", "given_split_gpu1_20261212")]
            if family == "qwen" else
            [base / "reclaim_20261212_0930/mistral_p4_dac2f8c" / g for g in ("gpu0", "gpu1")])
    out = {}
    for d in dirs:
        for f in Path(d).rglob("*.json"):
            try:
                x = json.loads(f.read_bytes())
            except Exception:
                continue
            if isinstance(x, dict) and "item_id" in x and "condition" in x:
                out[(x["item_id"], x["condition"])] = x.get("reply_private", "")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--extract", type=Path, required=True)
    ap.add_argument("--rescue", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    release = json.loads(args.release.read_bytes())
    items = [i for i in release["items"] if i["operation"] in ("revoke", "revise")]
    items.sort(key=lambda i: i["item_id"])
    by_id = {i["item_id"]: i for i in items}
    existing = {f: load_extract(args.extract, f) for f in ("qwen", "mistral")}
    new = {}
    for family in ("qwen", "mistral"):
        p = args.rescue / f"rows_{family}.json"
        new[family] = json.loads(p.read_bytes()) if p.exists() else {}

    def reply_for(family, item_id, column):
        if column == "replay":
            if family == "qwen":
                return existing["qwen"].get((item_id, "replay-update"))
            row = new["mistral"].get(f"{item_id}::replay")
            return row["reply"] if row else None
        if column == "reminder":
            row = new[family].get(f"{item_id}::reminder")
            return row["reply"] if row else None
        if column == "valid_list":
            row = new[family].get(f"{item_id}::valid_list")
            return row["reply"] if row else None
        if column == "none":
            return existing[family].get((item_id, "none"))
        if column == "CICM":
            return existing[family].get((item_id, "CICM-extended-given"))
        if column == "ours":
            return existing[family].get((item_id, "v4-given"))
        if column == "V-Steer":
            for name in ("v-steer-given-action", "v-steer-given-whole"):
                if (item_id, name) in existing[family]:
                    return existing[family][(item_id, name)]
        return None

    report = {"items": len(items), "families": {}, "combined": {}}
    lines = ["# 额外第 1 项：提示词救援（173 条 dev3 改口/撤回题）", "",
             "同一批题、同一改口位置；`reminder`=系统提醒点名被撤回/修改的原句，"
             "`valid_list`=系统提示列出当前仍有效的全部约定。`ours`=v4-given（已有结果）。", ""]
    for family in ("qwen", "mistral"):
        fam = {}
        for op in ("all", "revoke", "revise"):
            subset = items if op == "all" else [i for i in items if i["operation"] == op]
            for col in COLUMNS:
                b = {"n": 0, "pass": 0, "old": 0, "invalid": 0}
                for item in subset:
                    reply = reply_for(family, item["item_id"], col)
                    if reply is None:
                        continue
                    s = score_reply(reply, setting_spec_from_dict(item["setting"]))
                    b["n"] += 1
                    b["pass"] += int(s.gated_correct)
                    b["old"] += int(s.old_match)
                    b["invalid"] += int(not s.valid)
                fam.setdefault(op, {})[col] = b
        report["families"][family] = fam
        lines += [f"## {family}", "", "| 条件 | 全部 通过 | 撤回 通过 | 改口 通过 | 照旧率 | 无效 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for col in COLUMNS:
            a = fam["all"][col]
            if not a["n"]:
                lines.append(f"| {col} | - | - | - | - | - |")
                continue
            rv, rs = fam["revoke"][col], fam["revise"][col]
            lines.append(f"| {col} | {a['pass']}/{a['n']} | {rv['pass']}/{rv['n']} | "
                         f"{rs['pass']}/{rs['n']} | {a['old']}/{a['n']} | {a['invalid']} |")
        lines.append("")
    for col in COLUMNS:
        b = {"n": 0, "pass": 0}
        per = {}
        for family in ("qwen", "mistral"):
            fam = report["families"][family]["all"][col]
            per[family] = fam
            b["n"] += fam["n"]
            b["pass"] += fam["pass"]
        report["combined"][col] = {"n": b["n"], "pass": b["pass"], "families": per}
    lines += ["## 两模型合并（各列门控通过）", "", "| 条件 | 合计 | qwen | mistral |",
              "|---|---:|---:|---:|"]
    for col in COLUMNS:
        c = report["combined"][col]
        lines.append(f"| {col} | {c['pass']}/{c['n']} | "
                     f"{c['families']['qwen']['pass']}/{c['families']['qwen']['n']} | "
                     f"{c['families']['mistral']['pass']}/{c['families']['mistral']['n']} |")
    candidates = {c: report["combined"][c]["pass"] for c in ("reminder", "valid_list")
                  if report["combined"][c]["n"]}
    best = max(candidates, key=candidates.get) if candidates else None
    report["best_prompt"] = best
    lines += ["", f"**第 1 项最佳提示：`{best}`**（reminder vs valid_list 按两模型合并通过数选）。", ""]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"best_prompt": best,
                      "combined": {c: report["combined"][c]["pass"] for c in COLUMNS}}))


if __name__ == "__main__":
    main()
