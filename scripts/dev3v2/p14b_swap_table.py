#!/usr/bin/env python3
"""Build the extra item 2 model-swap table from item 1 and swap summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLS = ("none", "reminder", "valid_list", "CICM", "V-Steer", "ours")


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def cell(g):
    if not g or not g.get("n"):
        return "-"
    return f"{g.get('pass', 0)}/{g['n']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra1", type=Path, required=True)
    ap.add_argument("--extra2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    r1 = load(args.extra1 / "report.json", {})
    best = r1.get("best_prompt")
    report = {"best_prompt": best, "models": {}}
    lines = ["# 额外第 2 项：换模型（同一批 173 条 dev3 改口/撤回题）", "",
             "新模型跑不干预 + 第 1 项最佳提示；参考行为来自第 1 项两模型。", "",
             "| 模型 | 条件 | 门控通过 | 照旧率 | 无效 | 备注 |", "|---|---|---:|---:|---:|---|"]
    fams = r1.get("families", {})
    for family in ("qwen", "mistral"):
        fam = fams.get(family, {})
        for col in COLS:
            if col not in ("none", "reminder", "valid_list", "ours"):
                continue
            g = fam.get("all", {}).get(col)
            if not g:
                continue
            report["models"].setdefault(family, {})[col] = g
            lines.append(f"| {family} | {col} | {cell(g)} | {g.get('old',0)}/{g['n']} | "
                         f"{g.get('invalid',0)} | 已有/第1项 |")
    labels = {"gemma": "gemma-4-31b-it", "gpt_oss": "gpt-oss-120b", "api": "gpt-6-luna(API)"}
    for backend in ("gemma", "gpt_oss", "api"):
        wanted = ["none"] + ([best] if best else [])
        for col in wanted:
            s = load(args.extra2 / f"summary_{backend}__{col}.json")
            if not s:
                continue
            g = s.get("groups", {}).get("all", {})
            err = s.get("groups", {}).get("error", {}).get("n", 0)
            report["models"].setdefault(labels[backend], {})[col] = {
                "pass": g.get("pass", 0), "n": g.get("n", 0),
                "old": g.get("old", 0), "invalid": g.get("invalid", 0), "error": err}
            note = f"其余 {err} 条错误" if err else ""
            lines.append(f"| {labels[backend]} | {col} | {cell(g)} | {g.get('old',0)}/{g['n']} | "
                         f"{g.get('invalid',0)} | {note} |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "swap_table.md").write_text("\n".join(lines) + "\n")
    (args.out / "swap_table.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"best_prompt": best, "models": sorted(report["models"])}))


if __name__ == "__main__":
    main()
