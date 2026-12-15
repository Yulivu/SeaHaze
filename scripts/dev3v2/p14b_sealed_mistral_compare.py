#!/usr/bin/env python3
"""Compare frozen sealed Mistral prompt rows with native-token fixed rows.

Reads private row files only to compute aggregate counts and writes aggregate
JSON/Markdown.  Never prints or copies reply text or sealed item content.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.dev3v2 import p14b_sealed_eval as E

DEFAULT_OLD = Path("runs/p14b/sealed")
DEFAULT_NEW = Path("runs/p14b/sealed_mistral_fix")


def load_old_rows(root: Path):
    out = {}
    base = root / "rows" / "mistral"
    for f in sorted(base.glob("*/*/*.json")):
        row = json.loads(f.read_bytes())
        # Key by the prompt condition, using the file's method field.  Some
        # no-link-fallback attention rows (CICM/ours/V-Steer) also carry
        # condition="none"; keying by ``condition`` let those rows overwrite
        # the old prompt none row for the same item.
        method = row.get("method", row.get("condition"))
        key = f"{row['set']}::{row['mode']}::{row['item_id']}::{method}"
        out[key] = row
    return out


def load_new_rows(root: Path):
    path = root / "rows.json"
    if path.exists():
        return json.loads(path.read_bytes())
    out = {}
    for shard in sorted(root.glob("shard*")):
        f = shard / "rows.json"
        if not f.exists():
            continue
        for key, row in json.loads(f.read_bytes()).items():
            if key in out:
                raise SystemExit(f"duplicate fixed row key: {key}")
            out[key] = row
    return out


def label_flags(item):
    rt = item["reset_type"]
    op = item["operation"]
    content = rt in E.CONTENT_TYPES
    return {
        "all": True,
        "content": content,
        "way": not content,
        "revoke": op == "revoke",
        "revise": op == "revise",
        "content_revoke": content and op == "revoke",
        "content_revise": content and op == "revise",
        "way_revoke": (not content) and op == "revoke",
        "way_revise": (not content) and op == "revise",
        "T1": rt == "T1",
        "T8": rt == "T8",
    }


def summarize(rows, items):
    groups = {}
    for key, row in rows.items():
        setname, mode, item_id, cond = key.split("::")
        item = items[setname][item_id]
        flags = label_flags(item)
        for label, ok in flags.items():
            if not ok:
                continue
            gk = f"{setname}:{mode}:{cond}:{label}"
            b = groups.setdefault(gk, {
                "n": 0, "pass": 0, "valid": 0, "invalid": 0,
                "truncated": 0, "raw": 0,
            })
            b["n"] += 1
            b["pass"] += int(bool(row.get("gated")))
            b["valid"] += int(bool(row.get("valid")))
            b["invalid"] += int(not bool(row.get("valid")))
            b["truncated"] += int(bool(row.get("truncated")))
            b["raw"] += int(bool(row.get("raw")))
        # R breakdown for main changed items
        if setname == "main":
            for rfocus in ("revoke", "revise", "content_revoke", "content_revise"):
                if not flags[rfocus]:
                    continue
                gk = f"main:R{row.get('r_count')}:{mode}:{cond}:{rfocus}"
                b = groups.setdefault(gk, {"n": 0, "pass": 0})
                b["n"] += 1
                b["pass"] += int(bool(row.get("gated")))
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, default=DEFAULT_OLD)
    ap.add_argument("--new", type=Path, default=DEFAULT_NEW)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_NEW / "comparison.json")
    ap.add_argument("--out-md", type=Path, default=DEFAULT_NEW / "REPORT.md")
    args = ap.parse_args()

    release = json.loads(E.SEALED_RELEASE.read_bytes())
    keeps = E.keep_items()
    items = {
        "main": {i["item_id"]: i for i in release["items"]},
        "keep": {i["item_id"]: i for i in keeps},
    }
    old_all = load_old_rows(args.old)
    new_rows = load_new_rows(args.new)
    new_keys = set(new_rows)
    missing_old = new_keys - set(old_all)
    if missing_old:
        raise SystemExit(f"fixed keys missing from frozen rows: {len(missing_old)}")
    old_rows = {key: old_all[key] for key in new_keys}
    old_keys = set(old_rows)
    if old_keys != new_keys:
        raise SystemExit(f"key mismatch old={len(old_keys)} new={len(new_keys)}")

    old_summary = summarize(old_rows, items)
    new_summary = summarize(new_rows, items)
    keys = sorted(set(old_summary) | set(new_summary))

    comparisons = {}
    for key in keys:
        o = old_summary.get(key, {})
        n = new_summary.get(key, {})
        comparisons[key] = {"old": o, "new": n}

    agreement = Counter()
    per_group_agree = {}
    for key in sorted(old_keys):
        o, n = old_rows[key], new_rows[key]
        setname, mode, item_id, cond = key.split("::")
        same_reply = o.get("reply") == n.get("reply")
        same_gated = bool(o.get("gated")) == bool(n.get("gated"))
        same_valid = bool(o.get("valid")) == bool(n.get("valid"))
        agreement["n"] += 1
        agreement["reply_same"] += int(same_reply)
        agreement["gated_same"] += int(same_gated)
        agreement["valid_same"] += int(same_valid)
        transition = f"{int(bool(o.get('gated')))}->{int(bool(n.get('gated')))}"
        agreement[f"gated_{transition}"] += 1
        gkey = f"{setname}:{mode}:{cond}"
        b = per_group_agree.setdefault(gkey, {
            "n": 0, "reply_same": 0, "gated_same": 0, "valid_same": 0,
            "gated_0->1": 0, "gated_1->0": 0,
        })
        b["n"] += 1
        b["reply_same"] += int(same_reply)
        b["gated_same"] += int(same_gated)
        b["valid_same"] += int(same_valid)
        if transition == "0->1":
            b["gated_0->1"] += 1
        if transition == "1->0":
            b["gated_1->0"] += 1

    result = {
        "stage": "sealed_mistral_fix_compare",
        "rows": len(old_keys),
        "agreement": dict(agreement),
        "per_group_agreement": per_group_agree,
        "groups": comparisons,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True) + "\n")

    def cell(g, field):
        return g.get(field, 0)

    lines = [
        "# 封存 Mistral 提示行修复对比（旧文本重分词 vs 原生 token ids）",
        "",
        "- 范围：封存主表 `given/chained × none/replay/reminder` 1800 行 + 保持探针 `given/chained × none/replay` 804 行，共 2604 行。",
        "- 修复：`reset_mistral_tokenization.prepare_messages` 生成原生 token ids，经 vLLM `TokensPrompt` 输入；其余模型/采样/长度/阈值不变。",
        "- 旧封存结果与旧行文件未改动；本表只含聚合计数，不含回复或题面文本。",
        "",
        "## 主表（旧 -> 新）",
        "",
        "| 集合 | 位置 | 方法 | 口径 | n | 旧通过 | 新通过 | Δ | 旧有效 | 新有效 | 旧无效 | 新无效 | 旧截断 | 新截断 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    label_order = (
        "all", "content", "content_revoke", "content_revise",
        "way", "way_revoke", "way_revise", "revoke", "revise", "T1", "T8",
    )
    for setname in ("main", "keep"):
        for mode in ("given", "chained"):
            for cond in ("none", "replay", "reminder"):
                if setname == "keep" and cond == "reminder":
                    continue
                for label in label_order:
                    gk = f"{setname}:{mode}:{cond}:{label}"
                    if gk not in comparisons:
                        continue
                    o = comparisons[gk]["old"]
                    n = comparisons[gk]["new"]
                    lines.append(
                        f"| {setname} | {mode} | {cond} | {label} | {o.get('n', 0)} | "
                        f"{cell(o, 'pass')} | {cell(n, 'pass')} | {cell(n, 'pass') - cell(o, 'pass'):+d} | "
                        f"{cell(o, 'valid')} | {cell(n, 'valid')} | {cell(o, 'invalid')} | {cell(n, 'invalid')} | "
                        f"{cell(o, 'truncated')} | {cell(n, 'truncated')} |"
                    )
    lines += [
        "",
        "## 按 R=1/4/8（旧 -> 新）",
        "",
        "| R | 位置 | 方法 | 口径 | n | 旧通过 | 新通过 | Δ |",
        "|---:|---|---|---|---:|---:|---:|---:|",
    ]
    for r in (1, 4, 8):
        for mode in ("given", "chained"):
            for cond in ("none", "replay", "reminder"):
                for focus in ("revoke", "revise", "content_revoke", "content_revise"):
                    gk = f"main:R{r}:{mode}:{cond}:{focus}"
                    if gk not in comparisons:
                        continue
                    o = comparisons[gk]["old"]
                    n = comparisons[gk]["new"]
                    lines.append(
                        f"| {r} | {mode} | {cond} | {focus} | {o.get('n', 0)} | "
                        f"{o.get('pass', 0)} | {n.get('pass', 0)} | {n.get('pass', 0) - o.get('pass', 0):+d} |"
                    )
    lines += [
        "",
        "## 行级一致性（仅聚合）",
        "",
        "| 集合 | 位置 | 方法 | n | 回复完全相同 | 通过判定相同 | 有效判定相同 | 旧0→新1 | 旧1→新0 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for gkey in sorted(per_group_agree):
        if gkey.endswith(":reminder") and gkey.startswith("keep:"):
            continue
        setname, mode, cond = gkey.split(":")
        b = per_group_agree[gkey]
        lines.append(
            f"| {setname} | {mode} | {cond} | {b['n']} | {b['reply_same']} | "
            f"{b['gated_same']} | {b['valid_same']} | {b.get('gated_0->1', 0)} | {b.get('gated_1->0', 0)} |"
        )
    lines += [
        "",
        f"- 总行数：{agreement['n']}；回复完全一致：{agreement['reply_same']}；"
        f"通过判定一致：{agreement['gated_same']}；有效判定一致：{agreement['valid_same']}。",
        "",
    ]
    args.out_md.write_text("\n".join(lines))
    print(json.dumps({
        "rows": len(old_keys), "agreement": dict(agreement),
        "json": str(args.out_json), "md": str(args.out_md),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
