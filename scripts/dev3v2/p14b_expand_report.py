#!/usr/bin/env python3
"""Task 3 aggregate-only report for the expanded 10-cell benchmark.

Supports interim content-phase reporting (`--phase content`) and final full
report (default).  Reports per type x operation cell:
  * existing/new/total checked items and R distribution;
  * distinct source dialogs (total / existing / new / overlap);
  * Qwen/Gemma/Mistral x none/replay/reminder pass counts;
  * keep/mention probes on new histories and optional probe behavior pass counts.
Never prints item, question, or reply text.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

CONTENT_CELLS = (("T1", "revoke"), ("T8", "revoke"), ("T1", "revise"), ("T8", "revise"))
OTHER_CELLS = (("T2", "revoke"), ("T2", "revise"), ("T3", "revoke"), ("T3", "revise"),
               ("T4", "revoke"), ("T6", "revoke"))
ALL_CELLS = CONTENT_CELLS + OTHER_CELLS
FAMS = ("qwen", "gemma", "mistral")
CONDS = ("none", "replay", "reminder")


def load(path, default=None):
    path = Path(path)
    return json.loads(path.read_bytes()) if path.exists() else default


def load_rows(path):
    data = load(path, {})
    if not isinstance(data, dict):
        return {}
    out = {}
    for value in data.values():
        if isinstance(value, dict) and "item_id" in value:
            out[value["item_id"]] = value
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/expand"))
    ap.add_argument("--phase", choices=("content", "other"), default=None)
    ap.add_argument("--release", type=Path, default=None)
    ap.add_argument("--new-release", type=Path, default=None)
    ap.add_argument("--behavior", type=Path, default=None)
    ap.add_argument("--probe-behavior", type=Path, default=None)
    args = ap.parse_args()
    out = args.out
    cells = {"content": CONTENT_CELLS, "other": OTHER_CELLS}.get(args.phase, ALL_CELLS)
    release_path = args.release or (
        out / f"release_{args.phase}_private.json" if args.phase else out / "release_private.json")
    new_path = args.new_release or (
        out / args.phase / "selected_private.json" if args.phase else out / "release_new_private.json")
    release = load(release_path)
    new_release = load(new_path)
    if not release or not new_release:
        raise FileNotFoundError(f"release missing: {release_path} / {new_path}")
    all_items = release["items"] if isinstance(release, dict) else release
    new_items = new_release["items"] if isinstance(new_release, dict) else new_release
    new_ids = {i["item_id"] for i in new_items}

    base = []
    for path in (Path("runs/p14b/core3/scale1/release_private.json"),
                 Path("runs/p14b/content_style/core3_content_extra/release_private.json")):
        data = load(path)
        if data:
            base.extend(data["items"])
    base_ids = {i["item_id"] for i in base}
    # If release is phase-only, base_cell is inherited from release items.
    if args.phase:
        base_cell_ids = {i["item_id"] for i in all_items if i["item_id"] in base_ids}
    else:
        base_cell_ids = base_ids & {i["item_id"] for i in all_items}

    behavior_root = args.behavior or out / "behavior"
    rows = {(fam, cond): load_rows(behavior_root / fam / f"rows_{cond}.json")
            for fam in FAMS for cond in CONDS}

    probe_dir = out / f"probes_{args.phase}" if args.phase else out / "probes"
    probe_items_by_kind = {}
    for kind in ("keep", "mention"):
        data = load(probe_dir / f"{kind}_probes_private.json")
        if data:
            probe_items_by_kind[kind] = data["items"] if isinstance(data, dict) else data

    probe_behavior_root = args.probe_behavior or (
        out / f"behavior_probes_{args.phase}" if args.phase else out / "behavior_probes")
    probe_rows = {(fam, cond): load_rows(probe_behavior_root / fam / f"rows_{cond}.json")
                  for fam in FAMS for cond in CONDS}
    probe_present_ids = {i["item_id"] for kind_items in probe_items_by_kind.values() for i in kind_items}

    cell_data = {}
    for kind, op in cells:
        items = [i for i in all_items if i["reset_type"] == kind and i["operation"] == op]
        base_cell = [i for i in items if i["item_id"] in base_cell_ids]
        new_cell = [i for i in items if i["item_id"] in new_ids]
        r_counter = Counter(str(i["r_count"]) for i in items)
        sources_all = {i["base_id"] for i in items}
        sources_new = {i["base_id"] for i in new_cell}
        sources_base = {i["base_id"] for i in base_cell}
        beh = {}
        for fam in FAMS:
            for cond in CONDS:
                rmap = rows[(fam, cond)]
                got = [rmap[i["item_id"]] for i in items if i["item_id"] in rmap]
                beh[f"{fam}:{cond}"] = {
                    "n": len(items), "present": len(got),
                    "pass": sum(1 for r in got if r.get("gated")),
                    "valid": sum(1 for r in got if r.get("valid")),
                    "truncated": sum(1 for r in got if r.get("truncated")),
                }
        cell_data[f"{kind}:{op}"] = {
            "existing": len(base_cell), "new": len(new_cell), "total": len(items),
            "by_r": {str(r): r_counter.get(str(r), 0) for r in (1, 4, 8)},
            "source_dialogs_total": len(sources_all),
            "source_dialogs_existing": len(sources_base),
            "source_dialogs_new": len(sources_new),
            "source_dialogs_overlap": len(sources_base & sources_new),
            "behavior": beh,
        }

    probe_passes = {}
    for kind, items in probe_items_by_kind.items():
        probe_passes[kind] = {}
        for fam in FAMS:
            for cond in CONDS:
                rmap = probe_rows[(fam, cond)]
                got = [rmap[i["item_id"]] for i in items if i["item_id"] in rmap]
                probe_passes[kind][f"{fam}:{cond}"] = {
                    "n": len(items), "present": len(got),
                    "pass": sum(1 for r in got if r.get("gated")),
                    "valid": sum(1 for r in got if r.get("valid")),
                    "truncated": sum(1 for r in got if r.get("truncated")),
                }

    report = {
        "stage": "expand_report", "phase": args.phase or "all",
        "benchmark": {
            "existing": len(base_cell_ids), "new": len(new_ids), "total": len(all_items),
            "cells": cell_data,
            "new_distinct_sources": len({i["base_id"] for i in new_items}),
            "new_max_items_per_source": max(
                Counter(i["base_id"] for i in new_items).values(), default=0),
            "new_source_usage_distribution": dict(sorted(Counter(
                Counter(i["base_id"] for i in new_items).values()).items())),
        },
        "probes": {
            "counts": {k: len(v) for k, v in probe_items_by_kind.items()},
            "by_kind_by_cell": {
                k: dict(sorted(Counter(
                    f'{i["reset_type"]}:{i["operation"]}' for i in v).items()))
                for k, v in probe_items_by_kind.items()},
            "by_kind_by_sibling_type": {
                k: dict(sorted(Counter(
                    i["probe"]["sibling_reset_type"] for i in v).items()))
                for k, v in probe_items_by_kind.items()},
            "behavior": probe_passes,
        },
        "behavior_coverage": {
            f"{fam}:{cond}": len(rows[(fam, cond)]) for fam in FAMS for cond in CONDS},
    }
    suffix = f"_{args.phase}" if args.phase else ""
    (out / f"report{suffix}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")

    lines = [
        f"# Task 3：扩展题本（{args.phase or '最终'}）每格 ≥250 题聚合报告", "",
        f'- 范围：现有 {len(base_cell_ids)}；新增 {len(new_ids)}；合计 {len(all_items)}。',
        f'- 新增来源对话：{report["benchmark"]["new_distinct_sources"]} 个；单来源最多新增 '
        f'{report["benchmark"]["new_max_items_per_source"]} 题。',
        "- 行：每格列出现有/新增/合计、R=1/4/8、去重来源对话数（总/现有/新增）。", "",
        "## 1. 每格填充与来源对话数", "",
        "| 格 | 现有 | 新增 | 合计 | R1/R4/R8 | 来源对话 总/现有/新增 |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for kind, op in cells:
        c = cell_data[f"{kind}:{op}"]
        r = c["by_r"]
        lines.append(
            f'| {kind} {op} | {c["existing"]} | {c["new"]} | {c["total"]} | '
            f'{r["1"]}/{r["4"]}/{r["8"]} | '
            f'{c["source_dialogs_total"]}/{c["source_dialogs_existing"]}/{c["source_dialogs_new"]} |')
    lines += ["", "## 2. 行为通过数（pass/总题数；Qwen/Gemma/Mistral × none/replay/reminder）", "",
              "| 格 | qwen none | qwen replay | qwen reminder | gemma none | gemma replay | gemma reminder | mistral none | mistral replay | mistral reminder |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    any_behavior = False
    for kind, op in cells:
        c = cell_data[f"{kind}:{op}"]["behavior"]
        cols = []
        for fam in FAMS:
            for cond in CONDS:
                b = c[f"{fam}:{cond}"]
                if b["present"]:
                    any_behavior = True
                cols.append(f'{b["pass"]}/{b["n"]}' if b["present"] == b["n"]
                            else (f'{b["pass"]}/{b["n"]}*' if b["present"] else "—"))
        lines.append(f'| {kind} {op} | ' + " | ".join(cols) + " |")
    if not any_behavior:
        lines += ["", "（行为结果尚未落盘；待 Qwen/Gemma/Mistral none/replay/reminder 完成后重跑本报告。）"]
    lines += ["", "注：带 * 的单元格表示已落盘行数少于总题数，分母仍为总题数。", "",
              "## 3. 行为有效/截断（合计）", "",
              "| 模型 | 方法 | present | pass | valid | truncated |",
              "|---|---|---:|---:|---:|---:|"]
    for fam in FAMS:
        for cond in CONDS:
            rmap = rows[(fam, cond)]
            got = [rmap[i["item_id"]] for i in all_items if i["item_id"] in rmap]
            lines.append(
                f'| {fam} | {cond} | {len(got)} | {sum(1 for r in got if r.get("gated"))} | '
                f'{sum(1 for r in got if r.get("valid"))} | '
                f'{sum(1 for r in got if r.get("truncated"))} |')
    lines += ["", "## 4. 新历史 keep/mention 探针", ""]
    if probe_items_by_kind:
        lines += ["| 探针 | 数量 | 按 sibling 类型 | 按来源格（focus type×op） |",
                  "|---|---:|---|---|"]
        for kind in ("keep", "mention"):
            items = probe_items_by_kind.get(kind, [])
            sib = Counter(i["probe"]["sibling_reset_type"] for i in items)
            cells_p = Counter(f'{i["reset_type"]}:{i["operation"]}' for i in items)
            lines.append(
                f'| {kind} | {len(items)} | ' +
                ", ".join(f"{k} {v}" for k, v in sorted(sib.items())) + " | " +
                ", ".join(f"{k} {v}" for k, v in sorted(cells_p.items())) + " |")
        any_pb = any(v["present"] for kind in probe_passes for k, v in probe_passes[kind].items())
        if any_pb:
            lines += ["", "### 探针行为通过数（pass/总；Qwen/Gemma/Mistral × none/replay/reminder）", "",
                      "| 探针 | qwen none | qwen replay | qwen reminder | gemma none | gemma replay | gemma reminder | mistral none | mistral replay | mistral reminder |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for kind in ("keep", "mention"):
                if kind not in probe_passes:
                    continue
                cols = []
                for fam in FAMS:
                    for cond in CONDS:
                        b = probe_passes[kind][f"{fam}:{cond}"]
                        cols.append(f'{b["pass"]}/{b["n"]}' if b["present"] == b["n"]
                                    else (f'{b["pass"]}/{b["n"]}*' if b["present"] else "—"))
                lines.append(f'| {kind} | ' + " | ".join(cols) + " |")
    else:
        lines.append("（探针尚未生成。）")
    lines.append("")
    (out / f"REPORT{suffix}.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "stage": "expand_report_done", "phase": args.phase or "all",
        "existing": len(base_cell_ids), "new": len(new_ids), "total": len(all_items),
        "behavior_rows": report["behavior_coverage"],
        "probes": report["probes"]["counts"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
