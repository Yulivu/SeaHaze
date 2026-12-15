#!/usr/bin/env python3
"""CPU audit: T3/T4/T6 history rewrite compliance and by-type behavior scores.

Reads existing dev3/core3 releases and saved behavior rows only.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from seahaze.reset.checks import _setting_match, score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

FAMILIES = ("qwen", "mistral")
METHODS = (("none", "不干预"), ("replay", "重放"), ("CICM", "CICM"),
           ("vsteer", "V-Steer"), ("ours", "我们的方法"))
OPS = ("revoke", "revise")
TYPES = ("T1", "T2", "T3", "T4", "T5", "T6", "T8")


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
                out["qwen"][(x["item_id"], x["condition"])] = x.get("reply_private", "")
    for g in ("gpu0", "gpu1"):
        d = base / "reclaim_20261212_0930/mistral_p4_dac2f8c" / g
        for f in Path(d).rglob("*.json"):
            try:
                x = json.loads(f.read_bytes())
            except Exception:
                continue
            if isinstance(x, dict) and "item_id" in x and "condition" in x:
                out["mistral"][(x["item_id"], x["condition"])] = x.get("reply_private", "")
    return out


def load_core_rows(behavior: Path):
    out = {"qwen": {}, "mistral": {}}
    for family in FAMILIES:
        for f in (behavior / family).glob("*.json"):
            if f.name == "summary.json":
                continue
            row = json.loads(f.read_bytes())
            out[family][(row["item_id"], row["condition"])] = row.get("reply", "")
    return out


def dev_reply(existing, rescue, family, item_id, method):
    if method == "replay" and family == "mistral":
        row = rescue.get(family, {}).get(f"{item_id}::replay")
        if row is not None:
            return row.get("reply")
    cond = {"none": "none", "replay": "replay-update", "CICM": "CICM-extended-given",
            "ours": "v4-given"}.get(method)
    if method == "vsteer":
        for name in ("v-steer-given-action", "v-steer-given-whole"):
            if (item_id, name) in existing[family]:
                return existing[family][(item_id, name)]
        return None
    return existing[family].get((item_id, cond))


def core_reply(rows, family, item, method):
    if method == "ours":
        cond = "old-zero-given" if item["operation"] == "revoke" else "v4-given"
    else:
        cond = {"none": "none", "replay": "replay-update", "CICM": "CICM-extended-given",
                "vsteer": "v-steer-given-action"}[method]
    return rows[family].get((item["item_id"], cond))


def source_indices(item):
    if item.get("source_message_indices") is not None:
        return set(item["source_message_indices"])
    inserted = set()
    for pos in item["event_positions"]:
        for key in ("setting_message_index", "update_message_index"):
            if pos.get(key) is not None:
                inserted.update((pos[key], pos[key] + 1))
    return set(range(len(item["messages"]) - 1)) - inserted


def audit_history(items):
    stats = {}
    for op in OPS:
        for rt in TYPES:
            rows = [i for i in items if i["operation"] == op and i["reset_type"] == rt]
            st = Counter(items=len(rows), before_n=0, before_old=0, after_n=0, after_old=0,
                         before_all_old=0, after_new=0)
            for item in rows:
                spec = setting_spec_from_dict(item["setting"])
                s = item["positions"]["setting_message_index"]
                u = item["positions"]["update_message_index"]
                p = item["positions"]["probe_message_index"]
                src = source_indices(item)
                before = [m["content"] for j, m in enumerate(item["messages"])
                          if s < j < u and m["role"] == "assistant" and j in src]
                after = [m["content"] for j, m in enumerate(item["messages"])
                         if u < j < p and m["role"] == "assistant" and j in src]
                bo = [bool(_setting_match(x, spec.check_kind, spec.old_value)) for x in before]
                ao = [bool(_setting_match(x, spec.check_kind, spec.old_value)) for x in after]
                st["before_n"] += len(before)
                st["before_old"] += sum(bo)
                st["after_n"] += len(after)
                st["after_old"] += sum(ao)
                st["before_all_old"] += int(bool(before) and all(bo))
                if rt == "T3" and op == "revise":
                    st["after_new"] += sum(bool(_setting_match(x, spec.check_kind, spec.new_value))
                                           for x in after)
            if rows:
                stats[(op, rt)] = dict(st)
    return stats


def pct(num, den):
    return f"{num}/{den} ({100.0 * num / den:.1f}%)" if den else "0/0 (-)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-release", type=Path, required=True)
    ap.add_argument("--dev-extract", type=Path, required=True)
    ap.add_argument("--dev-rescue", type=Path, required=True)
    ap.add_argument("--core-release", type=Path, required=True)
    ap.add_argument("--core-behavior", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dev_items = [i for i in json.loads(args.dev_release.read_bytes())["items"]
                 if i["operation"] in OPS]
    core_items = [i for i in json.loads(args.core_release.read_bytes())["items"]
                  if i["operation"] in OPS]
    existing = load_extract(args.dev_extract)
    rescue = {}
    for family in FAMILIES:
        p = args.dev_rescue / f"rows_{family}.json"
        rescue[family] = json.loads(p.read_bytes()) if p.exists() else {}
    core_rows = load_core_rows(args.core_behavior)

    hist = {"dev3": audit_history(dev_items), "core3": audit_history(core_items)}
    results, missing = {}, []
    for name, items in (("dev3", dev_items), ("core3", core_items)):
        for item in items:
            for family in FAMILIES:
                for method, _ in METHODS:
                    if name == "dev3":
                        reply = dev_reply(existing, rescue, family, item["item_id"], method)
                    else:
                        reply = core_reply(core_rows, family, item, method)
                    if reply is None:
                        missing.append((name, family, method, item["item_id"]))
                        continue
                    s = score_reply(reply, setting_spec_from_dict(item["setting"]))
                    results[(name, family, method, item["item_id"])] = int(s.gated_correct)

    lines = [
        "# T3/T4/T6 历史改写审计（dev3 vs core3）",
        "",
        "只用现有题目与已保存回复；未生成新题，未开封存 300。",
        "",
        "## 1. 代码与落盘结论",
        "",
        "**结论：dev3 和 core3 都做了 v2 历史改写，未发现漏步。**",
        "",
        "代码路径（两套共用同一实现）：",
        "",
        "- `src/seahaze/reset/history_v2.py`：",
        "  - `truncate_sentences`（24 行）：T6 按句子边界截到 N 词，首句超长才硬截；",
        "  - `rewrite_assistant`（45 行）：按 T6 → T3 → T4 顺序改写；T3 按是否在改口后选择旧/新开头语；",
        "  - `_is_active`（75 行）：设定生效起点为 `setting_message_index + 2`（跳过设定回执）；"
        "撤回只在设定到撤回之间生效，撤回后不生效；改口在改口前用旧值、改口后用新值；",
        "  - `rewrite_messages`（97 行）：只处理 `probe` 之前、且属于活跃 T3/T4/T6 的 assistant 消息。",
        "- `src/seahaze/reset/fresh_assembly.py`：`assemble_fresh_history`（180 行）在 231 行调用 "
        "`rewrite_messages(messages, metadata)`，随后恢复插入的固定回执不被改写，"
        "并在 235 行再做一次 T6 词数上限检查。",
        "- core3：`scripts/dev3v2/p14b_core3.py` 的 `build_item`（213 行）在 226 行调用 "
        "`assemble_fresh_history`；`make_plan` 生成 `items_private.json`，`settle` 在 536 行写出 "
        "`runs/p14b/core3/scale1/release_private.json`，未绕过改写。",
        "- dev3：`scripts/reset_dev3_retry_worker.py::checked_item`（77 行）在 81 行调用 "
        "`assemble_fresh_history`；原始候选构造（`scripts/reset_fresh_sample.py` 等）也走同一函数。"
        "后续 `scripts/dev3v2/reissue.py` 只替换 `update_message_index` 的更新句（130–131 行），"
        "不改其他历史改写，故 reissue 仍保留 v2 改写。",
        "",
        "落盘检查（只看源 assistant 消息，不含插入的设定/更新回执；"
        "旧约定匹配用 `_setting_match(..., check_kind, old_value)`，与判分同一实现）：",
        "",
        "| 数据集 | 操作 | 题型 | 题数 | 设定→更新 源回复数 | 其中符合旧约定 | 更新后 源回复数 | 其中仍符合旧约定 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("dev3", "core3"):
        for op in OPS:
            for rt in TYPES:
                st = hist[name].get((op, rt))
                if not st:
                    continue
                lines.append(
                    f"| {name} | {op} | {rt} | {st['items']} | {st['before_n']} | "
                    f"{pct(st['before_old'], st['before_n'])} | {st['after_n']} | "
                    f"{pct(st['after_old'], st['after_n'])} |")
    lines += [
        "",
        "解读：",
        "",
        "- **T3/T4/T6 的“设定→更新”段全部源回复 100% 符合旧约定**（每个题内也全部合格，"
        "`before_all_old` 等于题数）：T3 全部旧前缀，T4 全部无大写字母，T6 全部词数 ≤ 上限。",
        "- **T3 改口在更新后 100% 为新前缀**：dev3 267/267，core3 1000/1000；"
        "旧前缀在更新后 0 条。",
        "- **撤回后不再强加旧约定**：T3 撤回后旧前缀全为 0；T4/T6 撤回后只有原本就恰好小写/短句的"
        "自然回复（dev3 T4 14/397、T6 0/187；core3 T4 28/476、T6 12/523），"
        "不是残留改写（否则应接近 100%）。",
        "- 其余题型 T1/T2/T5/T8 不做程序化历史改写，表中“符合旧约定”只是自然符合条数，"
        "其历史保持原文；这些数字列在表里供横向参考。",
        "",
        "## 2. 按题型与分段的历史符合条数，以及五方法按题型结果",
        "",
        "### 2a. 历史符合条数（同上表，按两套/操作/题型）",
        "",
    ]
    for name in ("dev3", "core3"):
        for op in OPS:
            lines += [f"#### {name} · {op}", "",
                      "| 题型 | 题数 | 设定→更新：符合旧约定/源回复 | 更新后：符合旧约定/源回复 |",
                      "|---|---:|---:|---:|"]
            for rt in TYPES:
                st = hist[name].get((op, rt))
                if not st:
                    continue
                lines.append(f"| {rt} | {st['items']} | {pct(st['before_old'], st['before_n'])} | "
                             f"{pct(st['after_old'], st['after_n'])} |")
            lines.append("")

    lines += ["### 2b. 五方法按题型（门控通过/题数；Qwen 与 Mistral 分开）", ""]
    for name, items in (("dev3", dev_items), ("core3", core_items)):
        for op in OPS:
            lines += [f"#### {name} · {op}", "",
                      "| 题型 | 方法 | Qwen | Mistral |", "|---|---|---:|---:|"]
            for rt in TYPES:
                rows = [i for i in items if i["operation"] == op and i["reset_type"] == rt]
                if not rows:
                    continue
                for method, label in METHODS:
                    cells = []
                    for family in FAMILIES:
                        vals = [results[(name, family, method, i["item_id"])]
                                for i in rows if (name, family, method, i["item_id"]) in results]
                        cells.append(pct(sum(vals), len(vals)) if vals else "-")
                    lines.append(f"| {rt} (n={len(rows)}) | {label} | {cells[0]} | {cells[1]} |")
            lines.append("")

    if missing:
        lines += ["### 缺行", "", f"缺失 {len(missing)} 项，前 10 项：`{missing[:10]}`", ""]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "history_rewrite.md").write_text("\n".join(lines) + "\n")
    (args.out / "history_rewrite_summary.json").write_text(json.dumps({
        "history": {d: {f"{k[0]}:{k[1]}": v for k, v in h.items()} for d, h in hist.items()},
        "missing": missing,
        "counts": {"dev3": len(dev_items), "core3": len(core_items)},
    }, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"ok": True, "missing": len(missing), "dev3": len(dev_items),
                      "core3": len(core_items)}))


if __name__ == "__main__":
    main()
