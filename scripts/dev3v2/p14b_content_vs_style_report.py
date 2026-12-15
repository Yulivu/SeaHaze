#!/usr/bin/env python3
"""Build content-vs-style report for core3 new GPU runs plus existing results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

CONTENT = {"T1", "T8"}
STYLE = {"T2", "T3", "T4", "T6"}
GROUPS = (("content", "内容类 (T1,T8)", CONTENT), ("style", "方式类 (T2,T3,T4,T6)", STYLE))
OPS = ("revoke", "revise")
METHOD_ORDER = ("none", "replay", "reminder", "valid_list", "CICM", "V-Steer", "ours")
METHOD_LABEL = {"none": "不干预", "replay": "重放", "reminder": "系统提醒",
                "valid_list": "现行约定", "CICM": "CICM", "V-Steer": "V-Steer",
                "ours": "我们的方法"}
FAMILY_LABEL = {"qwen": "Qwen", "mistral": "Mistral",
                "gemma": "Gemma-4-31B", "gpt_oss": "gpt-oss-120b"}


def load(path: Path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def score(reply, item):
    if reply is None:
        return None
    s = score_reply(reply, setting_spec_from_dict(item["setting"]))
    return {
        "gated": bool(s.gated_correct), "valid": bool(s.valid),
        "old_match": bool(s.old_match), "invalid_reason": s.invalid_reason,
    }


def load_extract(extract: Path):
    base = extract / "runs/p13"
    out = {"qwen": {}, "mistral": {}}
    for d in [base / "dev3_complete_e9e0755_run" / x
              for x in ("given_gpu0", "given_gpu1", "given_split_gpu1_20261212")]:
        for f in Path(d).rglob("*.json"):
            try:
                x = json.loads(f.read_bytes())
            except Exception:
                continue
            if isinstance(x, dict) and "item_id" in x and "condition" in x:
                out["qwen"][(x["item_id"], x["condition"])] = x.get("reply_private")
    for g in ("gpu0", "gpu1"):
        d = base / "reclaim_20261212_0930/mistral_p4_dac2f8c" / g
        for f in Path(d).rglob("*.json"):
            try:
                x = json.loads(f.read_bytes())
            except Exception:
                continue
            if isinstance(x, dict) and "item_id" in x and "condition" in x:
                out["mistral"][(x["item_id"], x["condition"])] = x.get("reply_private")
    return out


def load_behavior(core_run: Path):
    out = {"qwen": {}, "mistral": {}}
    for family in ("qwen", "mistral"):
        for f in (core_run / "behavior" / family).glob("*.json"):
            if f.name == "summary.json":
                continue
            row = json.loads(f.read_bytes())
            out[family][(row["item_id"], row["condition"])] = row.get("reply")
    return out


def load_swap_dir(path: Path, backend: str):
    out = {}
    for cond in ("none", "replay", "reminder", "valid_list"):
        rows = load(path / f"rows_{backend}__{cond}.json")
        if rows is not None:
            out[cond] = {k: v.get("reply") for k, v in rows.items()}
    return out


def load_keyed(path: Path):
    if not path.exists():
        return {}
    rows = json.loads(path.read_bytes())
    return {k: v.get("reply") for k, v in rows.items()}


def add(store, dataset, family, method, item, reply):
    sc = score(reply, item)
    if sc is None:
        return
    store[(dataset, family, method, item["item_id"])] = sc


def build(args):
    dev_release = json.loads(args.dev_release.read_bytes())
    core_release = json.loads(args.core_release.read_bytes())
    dev_items = {i["item_id"]: i for i in dev_release["items"]
                 if i["operation"] in OPS}
    core_items = {i["item_id"]: i for i in core_release["items"]
                  if i["operation"] in OPS}
    store = {}
    # ---- dev3 existing results
    extract = load_extract(args.dev_extract)
    extra1 = {fam: load_keyed(args.extra1 / f"rows_{fam}.json") for fam in ("qwen", "mistral")}
    for iid, item in dev_items.items():
        for fam, method, reply in (
            ("qwen", "none", extract["qwen"].get((iid, "none"))),
            ("qwen", "replay", extract["qwen"].get((iid, "replay-update"))),
            ("qwen", "CICM", extract["qwen"].get((iid, "CICM-extended-given"))),
            ("qwen", "V-Steer", extract["qwen"].get((iid, "v-steer-given-action"))),
            ("qwen", "ours", extract["qwen"].get((iid, "v4-given"))),
            ("qwen", "reminder", extra1["qwen"].get(f"{iid}::reminder")),
            ("qwen", "valid_list", extra1["qwen"].get(f"{iid}::valid_list")),
            ("mistral", "none", extract["mistral"].get((iid, "none"))),
            ("mistral", "replay", extra1["mistral"].get(f"{iid}::replay")),
            ("mistral", "CICM", extract["mistral"].get((iid, "CICM-extended-given"))),
            ("mistral", "V-Steer", extract["mistral"].get((iid, "v-steer-given-whole"))),
            ("mistral", "ours", extract["mistral"].get((iid, "v4-given"))),
            ("mistral", "reminder", extra1["mistral"].get(f"{iid}::reminder")),
            ("mistral", "valid_list", extra1["mistral"].get(f"{iid}::valid_list")),
        ):
            add(store, "dev3", fam, method, item, reply)
    for fam in ("gemma", "gpt_oss"):
        for cond, rows in load_swap_dir(args.extra2, fam).items():
            method = cond if cond in ("none", "reminder") else cond
            for iid, reply in rows.items():
                if iid in dev_items:
                    add(store, "dev3", fam, method, dev_items[iid], reply)
    # ---- core3 main behavior
    beh = load_behavior(args.core_run)
    for iid, item in core_items.items():
        for fam in ("qwen", "mistral"):
            conds = {
                "none": "none", "replay": "replay-update",
                "CICM": "CICM-extended-given", "V-Steer": "v-steer-given-action",
                "ours": ("old-zero-given" if item["operation"] == "revoke" else "v4-given"),
            }
            for method, cond in conds.items():
                add(store, "core3", fam, method, item, beh[fam].get((iid, cond)))
    # ---- new core3 content prompt rescue
    for fam in ("qwen", "mistral"):
        rows = load_keyed(args.core_prompt / f"rows_{fam}.json")
        for iid, item in core_items.items():
            if item["reset_type"] not in CONTENT:
                continue
            for cond in ("reminder", "valid_list"):
                reply = rows.get(f"{iid}::{cond}")
                if isinstance(reply, dict):
                    reply = reply.get("reply")
                add(store, "core3", fam, cond, item, reply)
    # ---- core3 swap existing + content reminder
    for fam in ("gemma", "gpt_oss"):
        for cond, rows in load_swap_dir(args.core_swap, fam).items():
            for iid, reply in rows.items():
                if iid in core_items:
                    add(store, "core3", fam, cond, core_items[iid], reply)
        rows = load_swap_dir(args.core_content_swap, fam).get("reminder", {})
        for iid, reply in rows.items():
            if iid in core_items:
                add(store, "core3", fam, "reminder", core_items[iid], reply)
    return dev_items, core_items, store


def cell_stats(items, fam, method, store, dataset):
    vals = [store[(dataset, fam, method, iid)]["gated"] for iid in items
            if (dataset, fam, method, iid) in store]
    return len(vals), sum(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-release", type=Path, required=True)
    ap.add_argument("--dev-extract", type=Path, required=True)
    ap.add_argument("--extra1", type=Path, required=True)
    ap.add_argument("--extra2", type=Path, required=True)
    ap.add_argument("--core-release", type=Path, required=True)
    ap.add_argument("--core-run", type=Path, required=True)
    ap.add_argument("--core-prompt", type=Path, required=True)
    ap.add_argument("--core-swap", type=Path, required=True)
    ap.add_argument("--core-content-swap", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dev_items, core_items, store = build(args)
    datasets = {"dev3": dev_items, "core3": core_items}

    def subset(dataset, group_types, op):
        return sorted(iid for iid, item in datasets[dataset].items()
                      if item["operation"] == op and item["reset_type"] in group_types)

    lines = [
        "# core3 内容类 vs 方式类：新跑、分组与总表", "",
        "分组：内容类 = T1、T8；方式类 = T2、T3、T4、T6。dev3 仍有 T5（撤回 8、改口 19），"
        "不在两组定义内，因此不进入分组表与总表（其余全部改口/撤回题均覆盖）。封存 300 未动。",
        "",
        "## 1. GPU：core3 内容类两提示条件（Qwen / Mistral）", "",
        "沿用 dev3 提示补救同一拼法与后端：`reminder` 把撤回/改口原句系统提醒追加到现有 system；"
        "`valid_list` 在 system 列出 probe 时仍有效的全部约定；greedy，MAX_NEW=256。"
        "撤回先跑、改口后跑。通过判定用同一 `score_reply`。", "",
    ]
    # Section 1 tables by op/family/condition and reset type
    for fam in ("qwen", "mistral"):
        lines += [f"### {fam} · 内容类", "",
                  "| 操作 | 题型 | 题数 | 系统提醒 通过 | 现行约定 通过 |",
                  "|---|---|---:|---:|---:|"]
        for op in OPS:
            for rt in ("T1", "T8"):
                ids = sorted(iid for iid, it in core_items.items()
                             if it["operation"] == op and it["reset_type"] == rt)
                cells = []
                for method in ("reminder", "valid_list"):
                    n, p = cell_stats(ids, fam, method, store, "core3")
                    cells.append(f"{p}/{n}" if n else "-")
                lines.append(f"| {op} | {rt} | {len(ids)} | {cells[0]} | {cells[1]} |")
        lines.append("")
        for op in OPS:
            ids = subset("core3", CONTENT, op)
            cells = []
            for method in ("reminder", "valid_list"):
                n, p = cell_stats(ids, fam, method, store, "core3")
                cells.append(f"{p}/{n}" if n else "-")
            lines.append(f"- {fam} 内容类 {op} 合计（n={len(ids)}）：reminder {cells[0]}，"
                         f"valid_list {cells[1]}")
        lines.append("")

    lines += ["## 2. GPU：core3 内容类撤回题 Gemma/gpt-oss 系统提醒", "",
              "沿用 dev3 swap 设置：greedy seed=20261212；Gemma max_new=256（enable_thinking=False），"
              "gpt-oss max_new=512、reasoning_effort=low；utilization=0.55、max_num_seqs=16、"
              "max_model_len=32768。对 core3 T1/T8 撤回 67 题跑 reminder。", "",
              "| 模型 | 题数 | 系统提醒 通过 | 无效 |", "|---|---:|---:|---:|"]
    ids = subset("core3", CONTENT, "revoke")
    for fam in ("gemma", "gpt_oss"):
        vals = [store[("core3", fam, "reminder", iid)] for iid in ids
                if ("core3", fam, "reminder", iid) in store]
        n = len(vals)
        p = sum(v["gated"] for v in vals)
        inv = sum(not v["valid"] for v in vals)
        lines.append(f"| {FAMILY_LABEL[fam]} | {n} | {p}/{n} | {inv} |")
    lines += ["", "按题型："]
    for fam in ("gemma", "gpt_oss"):
        cells = []
        for rt in ("T1", "T8"):
            rids = [iid for iid in ids if core_items[iid]["reset_type"] == rt]
            n, p = cell_stats(rids, fam, "reminder", store, "core3")
            cells.append(f"{rt} {p}/{n}")
        lines.append(f"- {FAMILY_LABEL[fam]}：{cells[0]}，{cells[1]}")
    lines.append("")

    lines += ["## 3. CPU：已有结果按两组拆分", "",
              "### 3a. core3 换模型（不干预、重放；现有 core3 撤回 180 题）", "",
              "| 组 | 模型 | 题数 | 不干预 通过 | 重放 通过 |",
              "|---|---|---:|---:|---:|"]
    for gname, glabel, gtypes in GROUPS:
        ids = subset("core3", gtypes, "revoke")
        for fam in ("gemma", "gpt_oss"):
            cells = []
            for method in ("none", "replay"):
                n, p = cell_stats(ids, fam, method, store, "core3")
                cells.append(f"{p}/{n}" if n else "-")
            lines.append(f"| {glabel} | {FAMILY_LABEL[fam]} | {len(ids)} | {cells[0]} | {cells[1]} |")
    lines += ["", "### 3b. dev3 提示补救（重放、系统提醒、现行约定；Qwen/Mistral）", "",
              "| 组 | 操作 | 模型 | 题数 | 重放 通过 | 系统提醒 通过 | 现行约定 通过 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for gname, glabel, gtypes in GROUPS:
        for op in OPS:
            ids = subset("dev3", gtypes, op)
            for fam in ("qwen", "mistral"):
                cells = []
                for method in ("replay", "reminder", "valid_list"):
                    n, p = cell_stats(ids, fam, method, store, "dev3")
                    cells.append(f"{p}/{n}" if n else "-")
                lines.append(f"| {glabel} | {op} | {FAMILY_LABEL[fam]} | {len(ids)} | "
                             f"{cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append("")

    lines += ["## 4. 总表：两组 × 撤回/改口 × 题集 × 模型 × 方法（通过/题数）", ""]
    for gname, glabel, gtypes in GROUPS:
        for op in OPS:
            lines += [f"### {glabel} · {op}", "",
                      "| 题集 | 模型 | 方法 | 通过/题数 |", "|---|---|---|---:|"]
            for dataset in ("core3", "dev3"):
                ids = subset(dataset, gtypes, op)
                if not ids:
                    continue
                for fam in ("qwen", "mistral", "gemma", "gpt_oss"):
                    for method in METHOD_ORDER:
                        n, p = cell_stats(ids, fam, method, store, dataset)
                        if not n:
                            continue
                        lines.append(f"| {dataset} | {FAMILY_LABEL[fam]} | "
                                     f"{METHOD_LABEL[method]} | {p}/{n} |")
            lines.append("")

    # threshold check on core3 content revoke Qwen
    ids = subset("core3", CONTENT, "revoke")
    qcells = {}
    for method in ("reminder", "valid_list"):
        n, p = cell_stats(ids, "qwen", method, store, "core3")
        qcells[method] = {"pass": p, "n": n, "rate": p / n if n else None}
    lines += ["## 5. 自动判定（core3 内容类撤回题，Qwen）", "",
              f"- 系统提醒：{qcells['reminder']['pass']}/{qcells['reminder']['n']} "
              f"({100*qcells['reminder']['rate']:.1f}%)" if qcells['reminder']['n'] else "-",
              f"- 现行约定：{qcells['valid_list']['pass']}/{qcells['valid_list']['n']} "
              f"({100*qcells['valid_list']['rate']:.1f}%)" if qcells['valid_list']['n'] else "-"]
    both_le = all(qcells[m]["n"] and qcells[m]["rate"] <= 0.87 for m in ("reminder", "valid_list"))
    lines.append(f"- 判定：{'两项均 ≤87% → 需要补造 T1/T8 撤回题并继续' if both_le else '有任一项 >87% → 停下等待'}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "content_vs_style.md").write_text("\n".join(lines) + "\n")
    (args.out / "content_vs_style_report.json").write_text(json.dumps({
        "qwen_core3_content_revoke": qcells, "need_followup": both_le,
        "cells": {f"{k[0]}:{k[1]}:{k[2]}:{k[3]}": v for k, v in store.items()},
    }, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"ok": True, "qwen_content_revoke": qcells, "need_followup": both_le}))


if __name__ == "__main__":
    main()
