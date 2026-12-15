#!/usr/bin/env python3
"""P14b content-vs-style item 1: core3 content-class prompt rescue.

Runs core3 T1/T8 revoke/revise items with Qwen or Mistral under reminder and
valid_list, reusing the exact dev3 prompt-rescue construction and backend.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.dev3v2.p14b_prompt_rescue import (
    MISTRAL,
    QWEN,
    RescueBackend,
    dump,
    load,
    reminder_messages,
    valid_list_messages,
)
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

CONDITIONS = ("reminder", "valid_list")
CONTENT_TYPES = ("T1", "T8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--family", choices=("qwen", "mistral"), required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", default="reminder,valid_list")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    conditions = tuple(args.conditions.split(","))
    for condition in conditions:
        if condition not in CONDITIONS:
            raise ValueError(condition)
    release = json.loads(args.release.read_bytes())
    items = [i for i in release["items"]
             if i["operation"] in ("revoke", "revise") and i["reset_type"] in CONTENT_TYPES]
    items.sort(key=lambda i: (0 if i["operation"] == "revoke" else 1, i["item_id"]))
    if args.limit:
        items = items[:args.limit]
    rows_path = args.out / f"rows_{args.family}.json"
    rows = load(rows_path, {})
    model = QWEN if args.family == "qwen" else MISTRAL
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_fresh_generate_stage import MemoryGuard

    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    try:
        backend = RescueBackend(str(model), model_family=args.family)
        try:
            for number, item in enumerate(items, 1):
                need = [c for c in conditions if f'{item["item_id"]}::{c}' not in rows]
                if not need:
                    continue
                ensure_gpu_headroom(args.gpu)
                backend.prepare(item)
                try:
                    for condition in need:
                        _, reply = backend.generate_rescue(condition)
                        score = score_reply(reply, setting_spec_from_dict(item["setting"]))
                        rows[f'{item["item_id"]}::{condition}'] = {
                            "item_id": item["item_id"], "condition": condition,
                            "operation": item["operation"], "reset_type": item["reset_type"],
                            "group": "content", "r_count": item["r_count"],
                            "reply": reply, "gated": bool(score.gated_correct),
                            "raw": bool(score.raw_correct), "valid": bool(score.valid),
                            "old_match": bool(score.old_match), "new_match": bool(score.new_match),
                            "invalid_reason": score.invalid_reason,
                        }
                finally:
                    backend.finish_item()
                if number % 5 == 0 or number == len(items):
                    dump(rows_path, rows)
                    print(json.dumps({"stage": "core3_content_prompt", "family": args.family,
                                      "done": number, "total": len(items),
                                      "rows": len(rows)}), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()
    dump(rows_path, rows)
    summary = {}
    for key, row in rows.items():
        c = row["condition"]
        b = summary.setdefault(c, {"n": 0, "pass": 0, "old": 0, "invalid": 0,
                                   "revoke_pass": 0, "revoke_n": 0,
                                   "revise_pass": 0, "revise_n": 0,
                                   "T1_pass": 0, "T1_n": 0, "T8_pass": 0, "T8_n": 0})
        b["n"] += 1
        b["pass"] += int(row["gated"])
        b["old"] += int(row["old_match"])
        b["invalid"] += int(not row["valid"])
        b[f'{row["operation"]}_n'] += 1
        b[f'{row["operation"]}_pass'] += int(row["gated"])
        b[f'{row["reset_type"]}_n'] += 1
        b[f'{row["reset_type"]}_pass'] += int(row["gated"])
    dump(args.out / f"summary_{args.family}.json",
         {"stage": "core3_content_prompt_done", "family": args.family,
          "conditions": list(conditions), "groups": summary})
    print(json.dumps({"stage": "core3_content_prompt_done", "family": args.family,
                      "groups": summary}), flush=True)


if __name__ == "__main__":
    main()
