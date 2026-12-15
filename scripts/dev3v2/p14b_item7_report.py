#!/usr/bin/env python3
"""Aggregate item 7 five-method behavior on combined >8000-token 60 revoke/60 revise."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

METHODS = {
    "revoke": [("none", "none"), ("replay-update", "replay-update"),
               ("CICM", "CICM-extended-given"), ("V-Steer", "v-steer-given-action"),
               ("ours", "old-zero-given")],
    "revise": [("none", "none"), ("replay-update", "replay-update"),
               ("CICM", "CICM-extended-given"), ("V-Steer", "v-steer-given-action"),
               ("ours", "v4-given")],
}


def tok_len(tok, item):
    idx = item["positions"]["probe_message_index"]
    return len(tok.apply_chat_template(item["messages"][:idx + 1], tokenize=True,
                                       add_generation_prompt=True, enable_thinking=False,
                                       return_dict=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core3", type=Path, default=Path("runs/p14b/core3/scale1/release_private.json"))
    ap.add_argument("--supp", type=Path, default=Path("runs/p14b/long8k/eval_supp/release_private.json"))
    ap.add_argument("--lengths", type=Path, default=Path("runs/p14b/long8k/item7_lengths.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/diag/item7_long8k.md"))
    ap.add_argument("--json-out", type=Path, default=Path("runs/p14b/diag/item7_long8k.json"))
    args = ap.parse_args()
    from transformers import AutoTokenizer
    from scripts.dev3v2 import p14b_core3 as C
    tok = AutoTokenizer.from_pretrained(str(C.QWEN), local_files_only=True)
    core_items = json.loads(args.core3.read_bytes())["items"]
    supp_items = json.loads(args.supp.read_bytes())["items"]
    core_long = [it for it in core_items if tok_len(tok, it) > 8000]
    counts = Counter(it["operation"] for it in core_long)
    report = {"core3_long": dict(counts), "supplement": dict(Counter(i["operation"] for i in supp_items)),
              "methods": {}}
    lines = ["# 第 7 项：>8K 撤回/改口各补到 60（五方法，两模型）", "",
             f"- 合并题集：core3 >8000 tokens 撤回 {counts['revoke']} + 改口 {counts['revise']}；"
             f"补量选中撤回 {report['supplement']['revoke']} + 改口 {report['supplement']['revise']}；"
             "合计各 60（共 120）。",
             "- 长度按实际分段（Qwen tokenizer，messages[:probe+1] 含 system 与 probe）：见长度表。", ""]
    # length tables from items JSON
    lens = json.loads(args.lengths.read_bytes())
    lines += ["## 合并 >8K 评测集长度分布（Qwen tokenizer，共 120 题）", "",
              "| 实际分档 | 撤回 | 改口 | 合计 |", "|---|---:|---:|---:|"]
    comb = lens.get("combined_long_bins", {})
    for b in ("<4K", "4-8K", "8-16K", ">=16K"):
        r = comb.get(f"revoke:{b}", 0)
        v = comb.get(f"revise:{b}", 0)
        lines.append(f"| {b} | {r} | {v} | {r + v} |")
    lines += ["", "## core3 全量 360 题长度分布（Qwen tokenizer）", "",
              "| 实际分档 | 撤回 | 改口 | 合计 |", "|---|---:|---:|---:|"]
    cb = lens.get("core3_bins", {})
    for b in ("<4K", "4-8K", "8-16K", ">=16K"):
        r = cb.get(f"revoke:{b}", 0)
        v = cb.get(f"revise:{b}", 0)
        lines.append(f"| {b} | {r} | {v} | {r + v} |")
    lines += ["", "## 补量选中 61 题长度分布（均为 >8000 tokens）", "",
              "| 实际分档 | 撤回 | 改口 | 合计 |", "|---|---:|---:|---:|"]
    sb = lens.get("supplement_selected_bins", {})
    for b in ("<4K", "4-8K", "8-16K", ">=16K"):
        r = sb.get(f"revoke:{b}", 0)
        v = sb.get(f"revise:{b}", 0)
        lines.append(f"| {b} | {r} | {v} | {r + v} |")
    lines += [""]
    for fam in ("qwen", "mistral"):
        lines += [f"## {fam}", "", "| 操作 | 方法 | 正确/总数 |", "|---|---|---:|"]
        for op in ("revoke", "revise"):
            items = [it for it in core_long if it["operation"] == op] + \
                    [it for it in supp_items if it["operation"] == op]
            for label, cond in METHODS[op]:
                n = 0; passed = 0; valid = 0
                by_src = {}
                for it in items:
                    if it["item_id"] in {x["item_id"] for x in core_items}:
                        p = Path("runs/p14b/core3/scale1/behavior") / fam / f'{it["item_id"]}__{cond}.json'
                        src = "core3"
                    else:
                        p = Path("runs/p14b/long8k/eval_supp/behavior") / fam / f'{it["item_id"]}__{cond}.json'
                        src = "supplement"
                    if not p.exists():
                        continue
                    row = json.loads(p.read_bytes())
                    n += 1; passed += int(row["gated"]); valid += int(row["valid"])
                    b = by_src.setdefault(src, {"n": 0, "pass": 0})
                    b["n"] += 1; b["pass"] += int(row["gated"])
                key = f"{fam}:{op}:{label}"
                report["methods"][key] = {"n": n, "pass": passed, "valid": valid, "sources": by_src}
                lines.append(f"| {op} | {label} | {passed}/{n} |")
        lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stage": "item7_report", "core3_long": report["core3_long"],
                      "supplement": report["supplement"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
