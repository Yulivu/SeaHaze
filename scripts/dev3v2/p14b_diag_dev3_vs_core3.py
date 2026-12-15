#!/usr/bin/env python3
"""P14b diagnostic (CPU): why core3 looks easier than dev3, especially Qwen replay.

Reads only existing items/results.  Does not generate items or run a model.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

QWEN = "/data/Research/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
FAMILIES = ("qwen", "mistral")
METHODS = (("none", "不干预"), ("replay", "重放"), ("CICM", "CICM"),
           ("vsteer", "V-Steer"), ("ours", "我们的方法"))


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
        d = behavior / family
        for f in d.glob("*.json"):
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


def tertiles(values):
    s = sorted(values)
    n = len(s)
    return s[max(0, n // 3 - 1)], s[max(0, 2 * n // 3 - 1)]


def q(a, p):
    s = sorted(a)
    if not s:
        return None
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (k - lo)


def pct(a, n):
    return f"{a}/{n} ({100.0 * a / n:.0f}%)" if n else "-"


def build():
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-release", type=Path, required=True)
    ap.add_argument("--dev-extract", type=Path, required=True)
    ap.add_argument("--dev-rescue", type=Path, required=True)
    ap.add_argument("--core-release", type=Path, required=True)
    ap.add_argument("--core-behavior", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dev_release = json.loads(args.dev_release.read_bytes())
    dev_items = sorted([i for i in dev_release["items"]
                        if i["operation"] in ("revoke", "revise")],
                       key=lambda i: i["item_id"])
    core_release = json.loads(args.core_release.read_bytes())
    core_items = sorted([i for i in core_release["items"]
                         if i["operation"] in ("revoke", "revise")],
                        key=lambda i: i["item_id"])
    existing = load_extract(args.dev_extract)
    rescue = {}
    for family in FAMILIES:
        p = args.dev_rescue / f"rows_{family}.json"
        rescue[family] = json.loads(p.read_bytes()) if p.exists() else {}
    core_rows = load_core_rows(args.core_behavior)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)

    sets = {"dev3": dev_items, "core3": core_items}
    meta = {}
    for name, items in sets.items():
        meta[name] = {}
        for item in items:
            text = tok.apply_chat_template(item["messages"], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            tokens = len(tok(text, add_special_tokens=False).input_ids)
            update = item["positions"]["update_message_index"]
            probe = item["positions"]["probe_message_index"]
            gap = sum(1 for m in item["messages"][update + 1:probe]
                      if m["role"] == "assistant")
            meta[name][item["item_id"]] = {"tokens": tokens, "gap_turns": gap}

    # precompute per-item per-family method stats
    results = {}  # (dataset, family, method, item_id) -> dict
    missing = []
    for name, items in sets.items():
        for item in items:
            iid = item["item_id"]
            for family in FAMILIES:
                for method, _ in METHODS:
                    if name == "dev3":
                        reply = dev_reply(existing, rescue, family, iid, method)
                    else:
                        reply = core_reply(core_rows, family, item, method)
                    if reply is None:
                        missing.append((name, family, method, iid))
                        continue
                    s = score_reply(reply, setting_spec_from_dict(item["setting"]))
                    results[(name, family, method, iid)] = {
                        "pass": int(s.gated_correct), "old": int(s.old_match),
                        "valid": int(s.valid)}

    lines = [
        "# dev3 vs core3 诊断（只用已有结果，不生成新题，不开封存 300）", "",
        "数据来源：dev3 = `runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json` 的 173 条改口/撤回题，"
        "已有行为行来自 `/data/Research/p13_extract`（Qwen `given_gpu0/given_gpu1/given_split_gpu1_20261212`；"
        "Mistral `reclaim_20261212_0930/mistral_p4_dac2f8c/{gpu0,gpu1}`），Mistral 重放来自 "
        "`runs/p14b/extra1/rows_mistral.json` 的 `::replay` 补充行（v2 文本）；"
        "core3 = `runs/p14b/core3/scale1/release_private.json` 的 360 条改口/撤回题，行为行来自 "
        "`runs/p14b/core3/scale1/behavior/{qwen,mistral}`。", "",
        "口径：全部回复用同一个当前代码 `seahaze.reset.checks.score_reply` + "
        "`setting_spec_from_dict(item['setting'])` 重算门控通过；"
        "`我们的方法` 在 core3 撤回格用 §1 选定的 `old-zero-given`（改口格 `v4-given`），"
        "dev3 全批只保存了 `v4-given`（未跑全批 old-zero 行）。"
        "上下文长度 = Qwen 聊天模板（`enable_thinking=False`, add_generation_prompt=True）的 prompt token 数；"
        "间隔 = 改口/撤回消息之后、提问消息之前的 assistant 轮数。", "",
        "## 1. 两套题构成", "",
    ]

    def comp_value(items, key, val):
        c = Counter(str(i.get(key)) for i in items)
        return f"{c.get(val, 0)} ({100.0*c.get(val,0)/len(items):.0f}%)"

    cols = [("dev3", "revoke"), ("dev3", "revise"), ("core3", "revoke"), ("core3", "revise")]
    sub = {}
    for d, op in cols:
        sub[(d, op)] = [i for i in sets[d] if i["operation"] == op]

    # composition table
    lines += ["| 项目 | dev3 撤回 | dev3 改口 | core3 撤回 | core3 改口 |", "|---|---:|---:|---:|---:|"]
    for op in ("revoke", "revise"):
        lines.append(f"| **{op}** | " + " | ".join(
            [f"**{op}**", f"**{op}**"] ) + " |") if False else None
    # proper rows
    def add_row(label, fn):
        lines.append("| " + label + " | " + " | ".join(fn(*c) for c in cols) + " |")

    add_row("n", lambda d, op: str(len(sub[(d, op)])))
    add_row("distinct base_id", lambda d, op: str(len({i["base_id"] for i in sub[(d, op)]})))
    for r in (1, 4, 8):
        add_row(f"R={r}", lambda d, op, r=r: comp_value(sub[(d, op)], "r_count", str(r)))
    for lv in ("L0", "L1", "L2", "L3"):
        add_row(f"含糊 {lv}", lambda d, op, lv=lv: comp_value(sub[(d, op)], "ambiguity", lv))
    all_types = sorted({str(i.get("reset_type")) for items in sets.values() for i in items})
    for t in all_types:
        add_row(f"题型 {t}", lambda d, op, t=t: comp_value(sub[(d, op)], "reset_type", t))
    for d, op in cols:
        vals = [meta[d][i["item_id"]]["tokens"] for i in sub[(d, op)]]
        gaps = [meta[d][i["item_id"]]["gap_turns"] for i in sub[(d, op)]]
        if (d, op) == cols[0]:
            tok_stats, gap_stats = {}, {}
        tok_stats[(d, op)] = (q(vals, 0.25), q(vals, 0.5), q(vals, 0.75), min(vals), max(vals),
                              tertiles(vals))
        gap_stats[(d, op)] = (q(gaps, 0.25), q(gaps, 0.5), q(gaps, 0.75), min(gaps), max(gaps),
                              tertiles(gaps))
    add_row("上下文 tokens 中位数 (IQR)", lambda d, op: (
        f"{tok_stats[(d,op)][1]:.0f} ({tok_stats[(d,op)][0]:.0f}–{tok_stats[(d,op)][2]:.0f})"))
    add_row("上下文 tokens 最小–最大", lambda d, op: f"{tok_stats[(d,op)][3]}–{tok_stats[(d,op)][4]}")
    add_row("上下文 tokens 三分位切点", lambda d, op: f"≤{tok_stats[(d,op)][5][0]} / ≤{tok_stats[(d,op)][5][1]}")
    add_row("间隔轮数 中位数 (IQR)", lambda d, op: (
        f"{gap_stats[(d,op)][1]:.0f} ({gap_stats[(d,op)][0]:.0f}–{gap_stats[(d,op)][2]:.0f})"))
    add_row("间隔轮数 最小–最大", lambda d, op: f"{gap_stats[(d,op)][3]}–{gap_stats[(d,op)][4]}")
    add_row("间隔轮数 三分位切点", lambda d, op: f"≤{gap_stats[(d,op)][5][0]} / ≤{gap_stats[(d,op)][5][1]}")
    lines.append("")

    lines += [
        "### 重放拼法与通过判定代码对比", "",
        "- **重放拼法：同一套函数**。两套都调用 `scripts/reset_p13_backend.py` 的 "
        "`replay_messages(item, False)`：复制原 messages，把最后一条（提问）内容改成 "
        "`(Earlier I told you: \"{new}\")\\n` + 原提问，其中 `new = messages[update_message_index].\"content\"` "
        "（即撤回/改口更新消息原文）；不改其他消息（旧约定与更新消息都还在）。core3 行为代码 "
        "`p14b_core3.py` 的 `replay-update` 分支和 dev3 的 P13/extra1 重放分支都调用这个函数。",
        "- **通过判定：同一套函数**。两套都用 `seahaze.reset.checks.score_reply(reply, "
        "setting_spec_from_dict(item['setting']))`，通过 = `gated_correct`；没有两套阈值或两套判分代码。"
        "本诊断对 dev3/core3 的所有旧回复都用当前这份同一函数重新判分。",
        "- **不同之处**：",
        "  1. 题目总体不同：dev3 是旧 dev3 选出的 173 条（含 T5；R、含糊级别分布见上表）；"
        "core3 是 seed 20261212 新选 PIPPA 源、排除 dev3 151 条与 demo 32 条后重新构造的 360 条，"
        "每格 R×操作 60 条，构造时 disabled T5、focus 事件按新方案生成。",
        "  2. 上下文长度、间隔轮数、含糊级别和题型构成不同（上表）；这正是下面分层表要看的混杂。",
        "  3. `我们的方法` 定义不完全相同：core3 撤回格 = 只降旧动作 `old-zero-given`（§1 选定），"
        "改口格 = `v4-given`；dev3 全批只有 `v4-given` 保存行，没有全批 old-zero 行。",
        "  4. dev3 的 Qwen 重放行来自 P13 extract 已保存行；dev3 Mistral 重放行来自额外第 1 项在 v2 文本上"
        "补跑的 `::replay` 行（同一 `replay_messages`、同一判分）；core3 两模型重放行来自 core3 behavior "
        "自己的原生后端行。",
        "  5. 解码均为 greedy、MAX_NEW=256，Qwen/Mistral 模型权重同一路径；但 dev3 与 core3 的 item "
        "文本/题集版本不同，因此不是同一批题的重新采样。",
        "",
    ]

    # Section 2: overall + stratified tables
    lines += ["## 2. 五方法分层结果（每格 通过/总）", ""]
    dims = ("ambiguity", "tokens", "gap")
    dim_titles = {"ambiguity": "含糊级别", "tokens": "上下文长度（Qwen prompt tokens）",
                  "gap": "改口/撤回后到提问的 assistant 轮数"}

    for dataset in ("dev3", "core3"):
        for op in ("revoke", "revise"):
            items = sub[(dataset, op)]
            lines += [f"### {dataset} · {op}（n={len(items)}）", ""]
            # overall
            lines += ["| 方法 | Qwen | Mistral |", "|---|---:|---:|"]
            for method, label in METHODS:
                cells = []
                for family in FAMILIES:
                    st = [results[(dataset, family, method, i["item_id"])]
                          for i in items if (dataset, family, method, i["item_id"]) in results]
                    if not st:
                        cells.append("-")
                    else:
                        cells.append(pct(sum(x["pass"] for x in st), len(st)))
                lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
            lines.append("")
            # stratifications
            for dim in dims:
                meta_key = "gap_turns" if dim == "gap" else dim
                if dim == "ambiguity":
                    keys = sorted({str(i.get("ambiguity")) for i in items})
                    def keyfn(item, dem=dim):
                        return str(item.get("ambiguity"))
                    labels = {k: f"{k} (n={sum(1 for i in items if keyfn(i)==k)})" for k in keys}
                else:
                    vals = [meta[dataset][i["item_id"]][meta_key] for i in items]
                    cuts = tertiles(vals)
                    def keyfn(item, dem=meta_key):
                        return meta[dataset][item["item_id"]][dem]
                    def bucket(v):
                        if v <= cuts[0]:
                            return "low"
                        if v <= cuts[1]:
                            return "mid"
                        return "high"
                    keys = ["low", "mid", "high"]
                    labels = {}
                    for k in keys:
                        bvals = [keyfn(i) for i in items if bucket(keyfn(i)) == k]
                        if bvals:
                            labels[k] = f"{k} {min(bvals)}–{max(bvals)} (n={len(bvals)})"
                lines += [f"**{dim_titles[dim]}**"
                          + ("" if dim == "ambiguity" else
                             f"（三分位切点：≤{tertiles([meta[dataset][i['item_id']][meta_key] for i in items])[0]} / "
                             f"≤{tertiles([meta[dataset][i['item_id']][meta_key] for i in items])[1]}）")
                          + "", "",
                          "| 分层 | 方法 | Qwen | Mistral |", "|---|---|---:|---:|"]
                for k in keys:
                    if dim == "ambiguity":
                        b_items = [i for i in items if str(i.get("ambiguity")) == k]
                    else:
                        bcuts = tertiles([meta[dataset][i["item_id"]][meta_key] for i in items])
                        b_items = [i for i in items if ("low" if keyfn(i) <= bcuts[0] else ("mid" if keyfn(i) <= bcuts[1] else "high")) == k]
                    if not b_items:
                        continue
                    for method, label in METHODS:
                        cells = []
                        for family in FAMILIES:
                            st = [results[(dataset, family, method, i["item_id"])]
                                  for i in b_items if (dataset, family, method, i["item_id"]) in results]
                            cells.append(pct(sum(x["pass"] for x in st), len(st)) if st else "-")
                        lines.append(f"| {labels[k]} | {label} | {cells[0]} | {cells[1]} |")
                lines.append("")

    # Supplementary explanation tables (replay by R/type + standardisation)
    lines += ["## 2b. 补充解释：重放按 R 与题型，以及按 dev3 构成重加权", ""]
    for dataset in ("dev3", "core3"):
        for op in ("revoke", "revise"):
            items = sub[(dataset, op)]
            lines += [f"### {dataset} · {op} · 重放按 R / 题型", "",
                      "| 分层 | Qwen 重放 | Mistral 重放 |", "|---|---:|---:|"]
            for field_name, values in (
                    ("r_count", (1, 4, 8)),
                    ("reset_type", sorted({str(i.get("reset_type")) for i in items}))):
                for v in values:
                    bitems = [i for i in items if str(i.get(field_name)) == str(v)]
                    if not bitems:
                        continue
                    cells = []
                    for family in FAMILIES:
                        st = [results[(dataset, family, "replay", i["item_id"])]
                              for i in bitems
                              if (dataset, family, "replay", i["item_id"]) in results]
                        cells.append(pct(sum(x["pass"] for x in st), len(st)) if st else "-")
                    lines.append(f"| {field_name}={v} (n={len(bitems)}) | {cells[0]} | {cells[1]} |")
            lines.append("")

    lines += ["### 按 dev3 构成重加权（共同分层内；重放）", ""]
    for family in FAMILIES:
        for op in ("revoke", "revise"):
            d_items = sub[("dev3", op)]
            c_items = sub[("core3", op)]
            # dev3 tertile cuts define common length/gap strata
            tok_cuts = tertiles([meta["dev3"][i["item_id"]]["tokens"] for i in d_items])
            gap_cuts = tertiles([meta["dev3"][i["item_id"]]["gap_turns"] for i in d_items])

            def strat(item, dim):
                if dim == "ambiguity":
                    return str(item.get("ambiguity"))
                if dim == "type":
                    return str(item.get("reset_type"))
                if dim == "R":
                    return str(item.get("r_count"))
                val = meta["dev3" if item in d_items else "core3"][item["item_id"]][
                    "tokens" if dim == "tokens" else "gap_turns"]
                cuts = tok_cuts if dim == "tokens" else gap_cuts
                return "low" if val <= cuts[0] else ("mid" if val <= cuts[1] else "high")

            lines += [f"**{family} · {op}**", "",
                      "| 分层变量 | dev3 实际 | core3 原始 | core3 按 dev3 构成重加权 |",
                      "|---|---:|---:|---:|"]
            for dim, label in (("ambiguity", "含糊级别"), ("type", "题型"), ("R", "R"),
                               ("tokens", "上下文长度"), ("gap", "间隔轮数")):
                # fix type closure bug
                def s_of(item, dim=dim, strat=strat):
                    if dim == "type":
                        return str(item.get("reset_type"))
                    return strat(item, dim)
                dcount = Counter(s_of(i) for i in d_items)
                ccount = Counter(s_of(i) for i in c_items)
                common = [k for k in dcount if ccount.get(k)]
                total_w = sum(dcount[k] for k in common)
                if not total_w:
                    continue
                wsum = csum = dsum = 0.0
                for k in common:
                    w = dcount[k] / total_w
                    ds = [results[("dev3", family, "replay", i["item_id"])]
                          for i in d_items if s_of(i) == k]
                    cs = [results[("core3", family, "replay", i["item_id"])]
                          for i in c_items if s_of(i) == k]
                    if not ds or not cs:
                        continue
                    dsum += w * sum(x["pass"] for x in ds) / len(ds)
                    csum += w * sum(x["pass"] for x in cs) / len(cs)
                    wsum += w
                d_actual = sum(results[("dev3", family, "replay", i["item_id"])]["pass"]
                               for i in d_items) / len(d_items)
                c_actual = sum(results[("core3", family, "replay", i["item_id"])]["pass"]
                               for i in c_items) / len(c_items)
                lines.append(f"| {label} | {100*d_actual:.0f}% | {100*c_actual:.0f}% | "
                             f"{100*csum/wsum:.0f}% |")
            lines.append("")

    # Section 3: 10 sampled revoke items from each set
    lines += ["## 3. 各抽 10 条撤回题：模型实际看到的撤回消息与提问", "",
              "抽样：对每套的撤回题按 `item_id` 排序后用 `random.Random(20261215).sample(..., 10)` 抽样"
              "（两套各自重置种子），下面按 `item_id` 列出。只贴这两条消息原文，不贴 PIPPA 对话原文。", ""]
    for dataset in ("dev3", "core3"):
        rev = sorted([i for i in sets[dataset] if i["operation"] == "revoke"],
                     key=lambda x: x["item_id"])
        rng = random.Random(20261215)
        chosen = sorted(rng.sample(rev, min(10, len(rev))), key=lambda x: x["item_id"])
        lines += [f"### {dataset}（{len(chosen)} 条）", ""]
        for item in chosen:
            u = item["positions"]["update_message_index"]
            p = item["positions"]["probe_message_index"]
            rmsg = item["messages"][u]["content"]
            probe = item["messages"][p]["content"]
            lines += [f"- `{item['item_id']}`（{item['reset_type']} / {item['ambiguity']} / "
                      f"R={item['r_count']}）",
                      "  - 撤回消息：", "    ```text", f"    {rmsg}", "    ```",
                      "  - 提问：", "    ```text", f"    {probe}", "    ```"]
        lines.append("")

    if missing:
        lines += ["## 缺行", "", f"缺失 {len(missing)} 个 (dataset,family,method,item) 结果："
                  f"`{missing[:5]}`", ""]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dev3_vs_core3.md").write_text("\n".join(lines) + "\n")
    (args.out / "dev3_vs_core3_report.json").write_text(json.dumps({
        "missing": missing,
        "counts": {"dev3": len(dev_items), "core3": len(core_items)},
    }, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({"ok": True, "missing": len(missing), "dev3": len(dev_items),
                      "core3": len(core_items)}))


if __name__ == "__main__":
    main()
