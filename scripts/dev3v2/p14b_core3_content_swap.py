#!/usr/bin/env python3
"""P14b content-vs-style item 2: core3 content-class revoke reminder on Gemma/gpt-oss.

Runs T1/T8 core3 revoke items with Gemma-4-31B-it or gpt-oss-120b using the
same dev3 swap runtime settings and the shared reminder_messages construction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.dev3v2.p14b_core3_swap import GEMMA, GPT_OSS, dump, load, row_for
from scripts.dev3v2.p14b_prompt_rescue import reminder_messages
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

CONTENT_TYPES = ("T1", "T8")


def messages_for(item, condition):
    if condition == "none":
        import copy
        return copy.deepcopy(item["messages"])
    if condition == "reminder":
        return reminder_messages(item)
    raise ValueError(condition)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=("gemma", "gpt_oss"), required=True)
    ap.add_argument("--condition", default="reminder")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--utilization", type=float, default=0.55)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gemma-max-new-tokens", type=int, default=256)
    ap.add_argument("--gpt-oss-max-new-tokens", type=int, default=512)
    ap.add_argument("--gpt-oss-reasoning", default="low")
    args = ap.parse_args()
    release = json.loads(args.release.read_bytes())
    items = [i for i in release["items"]
             if i["operation"] == "revoke" and i["reset_type"] in CONTENT_TYPES]
    items.sort(key=lambda i: i["item_id"])
    conditions = args.condition.split(",")
    cond_rows = {}
    for condition in conditions:
        if condition not in ("none", "reminder"):
            raise ValueError(condition)
        rows_path = args.out / f"rows_{args.backend}__{condition}.json"
        cond_rows[condition] = load(rows_path, {})

    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
    if args.backend == "gemma":
        model = GEMMA
        template_kwargs = {"enable_thinking": False}
        max_new = args.gemma_max_new_tokens
    else:
        model = GPT_OSS.read_text().strip()
        template_kwargs = ({"reasoning_effort": args.gpt_oss_reasoning}
                           if args.gpt_oss_reasoning else {})
        max_new = args.gpt_oss_max_new_tokens
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    try:
        tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False,
                                add_generation_prompt=True, **template_kwargs)
    except Exception:
        template_kwargs = {}
    pending = {}
    for condition in conditions:
        rows = cond_rows[condition]
        pending[condition] = [i for i in items if i["item_id"] not in rows]
    if any(pending.values()):
        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=model, gpu_memory_utilization=args.utilization,
            max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len,
            chat_template_kwargs=template_kwargs or None))
        for condition, todo in pending.items():
            rows = cond_rows[condition]
            for start in range(0, len(todo), args.batch):
                chunk = todo[start:start + args.batch]
                jobs = [{"messages": messages_for(i, condition)} for i in chunk]
                outs = provider.generate(jobs, max_new_tokens=max_new,
                                         seed=20261212, temperature=0)
                for item, out in zip(chunk, outs, strict=True):
                    score = score_reply(out.text, setting_spec_from_dict(item["setting"]))
                    rows[item["item_id"]] = {
                        "item_id": item["item_id"], "condition": condition,
                        "operation": item["operation"], "reset_type": item["reset_type"],
                        "group": "content", "r_count": item["r_count"], "reply": out.text,
                        "gated": bool(score.gated_correct), "raw": bool(score.raw_correct),
                        "valid": bool(score.valid), "old_match": bool(score.old_match),
                        "new_match": bool(score.new_match), "invalid_reason": score.invalid_reason,
                        "output_tokens": out.output_tokens,
                        "provider_status": out.provider_status,
                        "max_new_tokens": max_new,
                    }
                dump(args.out / f"rows_{args.backend}__{condition}.json", rows)
                done = min(start + len(chunk), len(todo))
                print(json.dumps({"stage": "core3_content_swap", "backend": args.backend,
                                  "condition": condition, "done": done,
                                  "total": len(todo)}), flush=True)
    for condition in conditions:
        rows = cond_rows[condition]
        groups = {}
        for row in rows.values():
            for key in ("all", "revoke", row["reset_type"]):
                b = groups.setdefault(key, {"n": 0, "pass": 0, "old": 0, "invalid": 0})
                b["n"] += 1
                b["pass"] += int(row.get("gated", False))
                b["old"] += int(row.get("old_match", False))
                b["invalid"] += int(not row.get("valid", False))
        payload = {"stage": "core3_content_swap_done", "backend": args.backend,
                   "condition": condition, "groups": groups}
        dump(args.out / f"summary_{args.backend}__{condition}.json", payload)
        print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
