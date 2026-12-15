#!/usr/bin/env python3
"""Aggregate item 5 keep-probe five-method behavior on R4/R8 revoke/revise."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

METHODS = {
    "revoke": [("none", "none"), ("replay-update", "replay-update"),
               ("CICM", "CICM-extended-given"), ("V-Steer", "v-steer-given-action"),
               ("ours", "old-zero-given")],
    "revise": [("none", "none"), ("replay-update", "replay-update"),
               ("CICM", "CICM-extended-given"), ("V-Steer", "v-steer-given-action"),
               ("ours", "v4-given")],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs/p14b/probes/core3/behavior_five"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/diag/item5_keep_probes.md"))
    ap.add_argument("--json-out", type=Path, default=Path("runs/p14b/diag/item5_keep_probes.json"))
    args = ap.parse_args()
    report = {}
    lines = ["# 第 5 项：R4/R8 撤回/改口题上保持探针（五方法）", "",
             "题数 240（R4/R8 × 撤回/改口 四格各 60）；同一探针，none 复用第 4 项不干预。", ""]
    for fam in ("qwen", "mistral"):
        rows = []
        d = args.root / fam
        if d.exists():
            for p in sorted(d.glob("*.json")):
                if p.name == "summary.json":
                    continue
                r = json.loads(p.read_bytes())
                if r.get("probe_kind") == "keep" and r.get("r_count") in (4, 8):
                    rows.append(r)
        lines += [f"## {fam}", "", "| 操作 | R | 方法 | 保持正确/总数 | 有效 |", "|---|---:|---|---:|---:|"]
        for op in ("revoke", "revise"):
            for R in (4, 8):
                for label, cond in METHODS[op]:
                    rs = [r for r in rows if r.get("source_operation") == op
                          and r.get("condition") == cond and r.get("r_count") == R]
                    n = len(rs); passed = sum(bool(r["gated"]) for r in rs)
                    valid = sum(bool(r["valid"]) for r in rs)
                    report[f"{fam}:{op}:R{R}:{label}"] = {"n": n, "pass": passed, "valid": valid}
                    if n:
                        lines.append(f"| {op} | {R} | {label} | {passed}/{n} | {valid}/{n} |")
        lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stage": "item5_report", "groups": len(report)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
