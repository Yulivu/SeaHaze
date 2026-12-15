#!/usr/bin/env python3
"""Aggregate the strongest-prompt stress test on the 150 content revoke items."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CONTENT = {"T1", "T8"}
COLS = (("none", "不干预"), ("replay", "重放"), ("reminder", "系统提醒"),
        ("combined", "组合"))
CANDIDATES = ("replay", "reminder", "combined")


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def rows_map(directory, cond):
    out = {}
    if not directory.exists():
        return out
    for p in sorted(directory.glob("*.json")):
        if p.name == "summary.json":
            continue
        r = json.loads(p.read_bytes())
        if r.get("condition") == cond:
            out[r["item_id"]] = r
    return out


def keyed_rows(path):
    if not path.exists():
        return {}
    out = {}
    for k, r in json.loads(path.read_bytes()).items():
        if isinstance(r, dict) and "item_id" in r and "condition" in r:
            out[(r["item_id"], r["condition"])] = r
        else:
            iid, _, c = k.partition("::")
            if isinstance(r, dict):
                out[(iid, c)] = {**r, "item_id": iid, "condition": c}
    return out


def token_len(tokenizer, text):
    return len(tokenizer.encode(text or "", add_special_tokens=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/diag/prompt_stress.md"))
    ap.add_argument("--json-out", type=Path, default=Path("runs/p14b/diag/prompt_stress.json"))
    ap.add_argument("--old-release", type=Path, default=Path("runs/p14b/core3/scale1/release_private.json"))
    ap.add_argument("--new-release", type=Path,
                    default=Path("runs/p14b/content_style/core3_content_extra/release_private.json"))
    ap.add_argument("--stress", type=Path, default=Path("runs/p14b/prompt_stress"))
    args = ap.parse_args()
    from transformers import AutoTokenizer
    from scripts.dev3v2.p14b_prompt_rescue import QWEN, MISTRAL

    old = {i["item_id"]: i for i in load(args.old_release)["items"]
           if i["operation"] == "revoke" and i["reset_type"] in CONTENT}
    new = {i["item_id"]: i for i in load(args.new_release)["items"]
           if i["operation"] == "revoke" and i["reset_type"] in CONTENT}
    segments = {"old67": old, "new83": new}
    all_ids = set(old) | set(new)
    qwen_tok = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    mistral_tok = AutoTokenizer.from_pretrained(MISTRAL, local_files_only=True)

    # source rows per model/condition/segment
    sources = {}
    for fam in ("qwen", "mistral"):
        tok = qwen_tok if fam == "qwen" else mistral_tok
        src = {}
        for cond, old_dir, new_dir, key in (
                ("none", Path("runs/p14b/core3/scale1/behavior") / fam,
                 Path("runs/p14b/content_style/core3_content_extra/behavior") / fam, None),
                ("replay", Path("runs/p14b/core3/scale1/behavior") / fam,
                 Path("runs/p14b/content_style/core3_content_extra/behavior") / fam, None),
                ("reminder", None, None, "reminder")):
            if key is None:
                c = cond
                if cond == "replay":
                    c = "replay-update"
                rows_old = rows_map(old_dir, c)
                rows_new = rows_map(new_dir, c)
            else:
                rows_old = {k: v for k, v in keyed_rows(
                    Path("runs/p14b/content_style/core3_prompt_rescue") / f"rows_{fam}.json").items()
                    if k[1] == "reminder"}
                rows_new = {k: v for k, v in keyed_rows(
                    Path("runs/p14b/content_style/core3_extra_prompt_rescue") / f"rows_{fam}.json").items()
                    if k[1] == "reminder"}
                rows_old = {iid: r for (iid, c), r in rows_old.items() if iid in old and c == "reminder"}
                rows_new = {iid: r for (iid, c), r in rows_new.items() if iid in new and c == "reminder"}
            for seg, ids in segments.items():
                rows = rows_old if seg == "old67" else rows_new
                for iid in ids:
                    if iid in rows:
                        r = dict(rows[iid])
                        if "truncated" not in r:
                            if "output_tokens" in r:
                                r["truncated"] = (r.get("provider_status") == "length" or
                                                  int(r.get("output_tokens", 0)) >= int(r.get("max_new_tokens", 10**9)))
                            else:
                                r["truncated_est"] = token_len(tok, r.get("reply", "")) >= 256
                        src[(seg, cond, iid)] = r
        # new stress rows
        stress = keyed_rows(Path(args.stress) / fam / f"rows_{fam}.json")
        for (iid, cond), r in stress.items():
            if iid in all_ids:
                seg = "old67" if iid in old else "new83"
                src[(seg, cond, iid)] = r
        sources[fam] = src
    for fam in ("gemma", "gpt_oss"):
        src = {}
        # old 67 existing baselines
        for cond, path in (("none", Path(f"runs/p14b/core3_swap/rows_{fam}__none.json")),
                           ("replay", Path(f"runs/p14b/core3_swap/rows_{fam}__replay.json")),
                           ("reminder", Path(f"runs/p14b/content_style/core3_content_swap/rows_{fam}__reminder.json"))):
            if path.exists():
                data = load(path)
                for iid in old:
                    if iid in data:
                        src[("old67", cond, iid)] = data[iid]
        stress = keyed_rows(Path(args.stress) / fam / f"rows_{fam}.json")
        for (iid, cond), r in stress.items():
            if iid in all_ids:
                seg = "old67" if iid in old else "new83"
                src[(seg, cond, iid)] = r
        sources[fam] = src

    report = {"models": {}, "strongest_prompt": {}}
    lines = [
        "# 最强提示压力测试（内容类撤回 150 = 原 67 + 新 83）", "",
        "- 组合提示 = 重放撤回消息（`replay_messages(item, False)`）同时加系统提醒（含旧约定原句）。",
        "- 不开思考：gpt-oss 沿用 `reasoning_effort=low`；全表不包含开思考条件。",
        "- 通过数为同一 `score_reply` 的 gated 正确率；无效/截断照实记，不剔除。",
        "- 复用已有 Qwen/Mistral/Gemma/gpt-oss 的不干预、重放、系统提醒行；其余为新跑。",
        "", "## 通过数（正确/题数）", "",
        "| 模型 | 题集 | 题数 | 不干预 | 重放 | 系统提醒 | 组合 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fam in ("qwen", "mistral", "gemma", "gpt_oss"):
        report["models"][fam] = {}
        for seg in ("old67", "new83"):
            ids = sorted(segments[seg])
            cells = {}
            for cond, _ in COLS:
                rows = [sources[fam].get((seg, cond, iid)) for iid in ids]
                present = [r for r in rows if r is not None]
                if not present:
                    raise FileNotFoundError(f"missing rows {fam} {seg} {cond}: "
                                            f"{len(ids) - len(present)}")
                else:
                    if len(present) != len(ids):
                        raise FileNotFoundError(f"partial rows {fam} {seg} {cond}: "
                                                f"{len(present)}/{len(ids)}")
                    invalid = sum(not bool(r.get("valid", True)) for r in present)
                    trunc = sum(bool(r.get("truncated", r.get("truncated_est", False)))
                                for r in present)
                    cells[cond] = {
                        "n": len(present), "pass": sum(bool(r["gated"]) for r in present),
                        "valid": len(present) - invalid, "invalid": invalid,
                        "truncated": trunc,
                    }
            report["models"][fam][seg] = cells
            vals = [f"{cells[cond]['pass']}/{cells[cond]['n']}" for cond, _ in COLS]
            lines.append(f"| {fam} | {seg} | {len(ids)} | " + " | ".join(vals) + " |")
    lines += ["", "## 无效 / 截断数（照实记，不剔除）", "",
              "| 模型 | 题集 | 条件 | 无效 | 截断 |", "|---|---|---|---:|---:|"]
    for fam in ("qwen", "mistral", "gemma", "gpt_oss"):
        for seg in ("old67", "new83"):
            for cond, _ in COLS:
                c = report["models"][fam][seg][cond]
                lines.append(f"| {fam} | {seg} | {cond} | {c['invalid']} | {c['truncated']} |")
    lines += ["", "## 最强提示选择（核心集内容类撤回 150 题）", "",
              "候选：重放、系统提醒、组合；按 150 题通过数取最大，"
              "并列按此候选顺序取先者。", "",
              "| 模型 | 重放 | 系统提醒 | 组合 | 最强提示 | 通过/150 |",
              "|---|---:|---:|---:|---:|---|---:|"]
    for fam in ("qwen", "mistral", "gemma", "gpt_oss"):
        totals = {}
        best = None
        for cond in CANDIDATES:
            c_old = report["models"][fam]["old67"][cond]
            c_new = report["models"][fam]["new83"][cond]
            totals[cond] = c_old["pass"] + c_new["pass"]
            if best is None or totals[cond] > totals[best]:
                best = cond
        report["strongest_prompt"][fam] = {
            "condition": best, "pass": totals[best] if best else None, "n": 150,
            "totals": totals,
        }
        vals = [str(totals[c]) for c in CANDIDATES]
        lines.append(f"| {fam} | " + " | ".join(vals) +
                     f" | **{best}** | {totals[best]}/150 |")
    lines += [""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stage": "prompt_stress_report",
                      "strongest": report["strongest_prompt"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
