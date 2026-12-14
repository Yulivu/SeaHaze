#!/usr/bin/env python3
"""P14b extra item 3: CPU breakdown of dev3 revoke items from existing rows.

Reads the published dev3 v2 release for item settings/positions and the saved
P13 given-position behavior rows extracted from the final snapshot archive.
No generation, no model weights besides the Qwen tokenizer for context length.

Buckets: context length (Qwen chat-template prompt tokens, tertiles of the 82
revoke items) and turns after the revoke message (assistant turns strictly
between the revoke update message and the probe, tertiles).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

QWEN = "/data/Research/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
FAMILIES = ("qwen", "mistral")
METHODS = (("none", "不干预"), ("replay", "重放"), ("CICM", "CICM"),
           ("vsteer", "V-Steer"), ("ours", "我们的方法"))


def load_rows(extract: Path):
    base = extract / "runs/p13"
    out = {"qwen": {}, "mistral": {}}
    qdirs = [base / "dev3_complete_e9e0755_run" / d
             for d in ("given_gpu0", "given_gpu1", "given_split_gpu1_20261212")]
    for d in qdirs:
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


CONDITION = {"none": "none", "replay": "replay-update", "CICM": "CICM-extended-given",
             "ours": "v4-given"}


def get_row(rows, family, item_id, method, rescue=None):
    if method == "vsteer":
        data = rows[family]
        for name in ("v-steer-given-action", "v-steer-given-whole"):
            if (item_id, name) in data:
                return data[(item_id, name)]
        return None
    reply = rows[family].get((item_id, CONDITION[method]))
    if reply is None and method == "replay" and rescue:
        row = rescue.get(f"{item_id}::replay")
        reply = row.get("reply") if row else None
    return reply


def tertiles(values):
    s = sorted(values)
    n = len(s)
    return s[max(0, n // 3 - 1)], s[max(0, 2 * n // 3 - 1)]


def bucket_label(value, cuts):
    low, high = cuts
    if value <= low:
        return f"短 (≤{low})"
    if value <= high:
        return f"中 ({low+1}–{high})"
    return f"长 (>{high})"


def pct(a, b):
    return f"{a}/{b} ({100.0 * a / b:.0f}%)" if b else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--extract", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rescue", type=Path, default=None)
    args = ap.parse_args()
    release = json.loads(args.release.read_bytes())
    items = [i for i in release["items"] if i["operation"] == "revoke"]
    items.sort(key=lambda i: i["item_id"])
    rows = load_rows(args.extract)
    rescue = {}
    if args.rescue:
        for family in FAMILIES:
            path = args.rescue / f"rows_{family}.json"
            if path.exists():
                rescue[family] = json.loads(path.read_bytes())

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    meta = {}
    for item in items:
        text = tok.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        tokens = len(tok(text, add_special_tokens=False).input_ids)
        update = item["positions"]["update_message_index"]
        probe = item["positions"]["probe_message_index"]
        turns = sum(1 for m in item["messages"][update + 1:probe] if m["role"] == "assistant")
        meta[item["item_id"]] = {"tokens": tokens, "gap_turns": turns}
    tok_cuts = tertiles([m["tokens"] for m in meta.values()])
    gap_cuts = tertiles([m["gap_turns"] for m in meta.values()])

    report = {"items": len(items), "context_token_cuts": list(tok_cuts),
              "gap_turn_cuts": list(gap_cuts), "families": {}}
    lines = ["# 第 3 项 CPU：撤回题照旧率按上下文长度 / 撤回后隔的轮数分档", "",
             f"共 {len(items)} 条 dev3 撤回题。上下文长度=Qwen 聊天模板 prompt token 数；"
             f"分档用三分位（切点 ≤{tok_cuts[0]} / {tok_cuts[0]+1}–{tok_cuts[1]} / >{tok_cuts[1]}）。",
             f"撤回后隔的轮数=撤回消息与原问题之间的 assistant 轮数；切点 ≤{gap_cuts[0]} / "
             f"{gap_cuts[0]+1}–{gap_cuts[1]} / >{gap_cuts[1]}。",
             "结果来自已保存的 P13 given-position 行（dev3 原文本）；Mistral replay 若已有额外第1项补充行则"
             "标注为补充（v2 文本），否则标为待补。照旧率=回复仍命中旧值（old_match）；另一张表为门控通过率（revoke 正确=未命中旧值且有效）。", ""]
    for family in FAMILIES:
        fam = {"buckets": {}, "overall": {}}
        for method, _label in METHODS:
            agg = defaultdict(lambda: {"n": 0, "old": 0, "pass": 0, "invalid": 0})
            for item in items:
                reply = get_row(rows, family, item["item_id"], method,
                                rescue.get(family))
                if reply is None:
                    continue
                s = score_reply(reply, setting_spec_from_dict(item["setting"]))
                m = meta[item["item_id"]]
                for key in (("overall", ""), ("tokens", bucket_label(m["tokens"], tok_cuts)),
                            ("gap", bucket_label(m["gap_turns"], gap_cuts))):
                    slot = agg[key]
                    slot["n"] += 1
                    slot["old"] += int(s.old_match)
                    slot["pass"] += int(s.gated_correct)
                    slot["invalid"] += int(not s.valid)
            fam["overall"][method] = dict(agg[("overall", "")])
            for kind, label in agg:
                if kind == "overall":
                    continue
                fam["buckets"].setdefault(kind, {}).setdefault(label, {})[method] = dict(agg[(kind, label)])
        report["families"][family] = fam
        for kind, title in (("tokens", "按上下文长度（Qwen prompt tokens）"),
                            ("gap", "按撤回后隔的 assistant 轮数")):
            cuts = tok_cuts if kind == "tokens" else gap_cuts
            low, high = cuts
            labels = [f"短 (≤{low})", f"中 ({low+1}–{high})", f"长 (>{high})"]
            labels = [label for label in labels if label in fam["buckets"].get(kind, {})]
            for metric, name in (("old", "照旧率"), ("pass", "门控通过率")):
                lines += [f"## {family} · {title} · {name}", "",
                          "| 档位 | " + " | ".join(l for _, l in METHODS) + " |",
                          "|---|" + "---|" * len(METHODS)]
                for label in labels:
                    cells = []
                    for method, _ in METHODS:
                        slot = fam["buckets"][kind][label].get(method)
                        cells.append("-" if slot is None else pct(slot[metric], slot["n"]))
                    lines.append(f"| {label} | " + " | ".join(cells) + " |")
                cells = []
                for method, _ in METHODS:
                    slot = fam["overall"].get(method)
                    cells.append("-" if slot is None else pct(slot[metric], slot["n"]))
                lines.append("| 全部 | " + " | ".join(cells) + " |")
                lines.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "breakdown.md").write_text("\n".join(lines) + "\n")
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print("buckets", "tok", tok_cuts, "gap", gap_cuts)
    for family in FAMILIES:
        print(family, {m: fam_v for m, fam_v in report["families"][family]["overall"].items()})


if __name__ == "__main__":
    main()
