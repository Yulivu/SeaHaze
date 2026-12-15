#!/usr/bin/env python3
"""Item 7: select >8000-token supplements so revoke/revise each reach 60.

Computes actual Qwen-token lengths on messages[:probe+1], creates a
deterministic selected supplement release for five-method behavior, and writes
length-bin summaries.  Never prints item contents.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def bins_for(items, tokenizer):
    rows = []
    counts = Counter()
    for item in items:
        idx = item["positions"]["probe_message_index"]
        n = len(tokenizer.apply_chat_template(
            item["messages"][:idx + 1], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False))
        op = item["operation"]
        b = ("<4K" if n < 4000 else "4-8K" if n < 8000 else "8-16K" if n < 16000 else ">=16K")
        counts[(op, b)] += 1
        rows.append((item, n, b))
    return rows, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core3", type=Path, default=Path("runs/p14b/core3/scale1/release_private.json"))
    ap.add_argument("--supp", type=Path, default=Path("runs/p14b/long8k/core3_fill/release_private.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/p14b/long8k/eval_supp"))
    ap.add_argument("--report", type=Path, default=Path("runs/p14b/long8k/item7_lengths.json"))
    args = ap.parse_args()
    from transformers import AutoTokenizer
    from scripts.dev3v2 import p14b_core3 as C
    tok = AutoTokenizer.from_pretrained(str(C.QWEN), local_files_only=True)
    core_items = json.loads(args.core3.read_bytes())["items"]
    supp_items = json.loads(args.supp.read_bytes())["items"]
    core_rows, core_counts = bins_for(core_items, tok)
    supp_rows, supp_counts = bins_for(supp_items, tok)
    core_long = {"revoke": sum(1 for op, b in core_counts.elements() if False), "revise": 0}
    # recompute >8000 counts explicitly
    core_long = Counter()
    for item, n, b in core_rows:
        if n > 8000:
            core_long[item["operation"]] += 1
    need = {op: max(0, 60 - core_long[op]) for op in ("revoke", "revise")}
    accepted = [it for it, n, b in supp_rows if n > 8000]
    selected = []
    for op in ("revoke", "revise"):
        pool = sorted([it for it in accepted if it["operation"] == op],
                      key=lambda it: it["item_id"])
        selected.extend(pool[:need[op]])
        print(json.dumps({"select": op, "accepted": len(pool), "need": need[op],
                          "selected": min(len(pool), need[op])}))
    sel_rows, sel_counts = bins_for(selected, tok)
    combined = Counter(core_counts) + Counter(sel_counts)
    summary = {
        "stage": "item7_eval",
        "threshold_tokens": 8000,
        "core3_long": dict(core_long),
        "supplement_accepted_long": dict(Counter(it["operation"] for it in accepted)),
        "needed": need,
        "selected": dict(Counter(it["operation"] for it in selected)),
        "selected_items": len(selected),
        "core3_bins": {f"{op}:{b}": v for (op, b), v in sorted(core_counts.items())},
        "supplement_selected_bins": {f"{op}:{b}": v for (op, b), v in sorted(sel_counts.items())},
        "combined_long_bins": {f"{op}:{b}": v for (op, b), v in sorted(combined.items()) if b in ("8-16K", ">=16K")},
        "core3_long_lengths": {"min": min((n for _, n, _ in core_rows if False), default=None)},
    }
    # selected release
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if (out / "release_private.json").exists():
        raise FileExistsError("selected item7 release already exists")
    C.private_write(out / "release_private.json", {"version": "p14b-item7-selected", "items": selected})
    # per-op lengths
    for op in ("revoke", "revise"):
        lens = [n for it, n, b in sel_rows if it["operation"] == op]
        summary[f"selected_{op}_lengths"] = {"n": len(lens), "min": min(lens), "max": max(lens)}
    C.dump(args.report, summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
