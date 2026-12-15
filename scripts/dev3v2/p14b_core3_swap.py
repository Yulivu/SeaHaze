#!/usr/bin/env python3
"""P14b diagnostic item 4: swap model on core3 revoke items.

Runs the 180 core3 revoke items with Gemma-4-31B-it or gpt-oss-120b under
none and replay (replay_messages(item, False), the same replay construction as
the dev3 replay rows).  Model/runtime settings follow the dev3 swap run:
Gemma max_new_tokens=256, gpt-oss max_new_tokens=512 with reasoning_effort=low,
gpu_memory_utilization=0.55, max_num_seqs=16, max_model_len=32768, greedy decode.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from scripts.reset_p13_backend import replay_messages
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

GEMMA = "/data/Research/models/gemma-4-31b-it/842da3794eaa0b77d5f08bae87a17459d91ff475"
GPT_OSS = Path("/tmp/gpt_oss_path.txt")
CONDITIONS = ("none", "replay")


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def dump(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def messages_for(item, condition):
    if condition == "none":
        return copy.deepcopy(item["messages"])
    if condition == "replay":
        return replay_messages(item, False)
    raise ValueError(condition)


def row_for(item, condition, reply, extra=None):
    score = score_reply(reply, setting_spec_from_dict(item["setting"]))
    row = {"item_id": item["item_id"], "condition": condition,
           "operation": item["operation"], "r_count": item["r_count"],
           "reset_type": item["reset_type"], "reply": reply,
           "gated": bool(score.gated_correct), "raw": bool(score.raw_correct),
           "valid": bool(score.valid), "old_match": bool(score.old_match),
           "new_match": bool(score.new_match), "invalid_reason": score.invalid_reason}
    if extra:
        row.update(extra)
    return row


def run_local(args, items, cond_rows):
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
    for condition in cond_rows:
        rows = cond_rows[condition]
        pending[condition] = [i for i in items if i["item_id"] not in rows]
    if not any(pending.values()):
        return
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
                rows[item["item_id"]] = row_for(item, condition, out.text,
                                                {"output_tokens": out.output_tokens,
                                                 "provider_status": out.provider_status,
                                                 "max_new_tokens": max_new})
            dump(args.out / f"rows_{args.backend}__{condition}.json", rows)
            done = min(start + len(chunk), len(todo))
            print(json.dumps({"stage": "core3_swap", "backend": args.backend,
                              "condition": condition, "done": done,
                              "total": len(todo)}), flush=True)


def summarize(rows, args, items):
    groups = {}
    for row in rows.values():
        for key in ("all", "revoke", f'R{row["r_count"]}'):
            b = groups.setdefault(key, {"n": 0, "pass": 0, "old": 0, "invalid": 0})
            b["n"] += 1
            b["pass"] += int(row.get("gated", False))
            b["old"] += int(row.get("old_match", False))
            b["invalid"] += int(not row.get("valid", False))
    payload = {"stage": "core3_swap_done", "backend": args.backend,
               "condition": args.condition, "groups": groups}
    dump(args.out / f"summary_{args.backend}__{args.condition}.json", payload)
    print(json.dumps(payload), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=("gemma", "gpt_oss"), required=True)
    ap.add_argument("--condition", default="none,replay")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--utilization", type=float, default=0.55)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gemma-max-new-tokens", type=int, default=256)
    ap.add_argument("--gpt-oss-max-new-tokens", type=int, default=512)
    ap.add_argument("--gpt-oss-reasoning", default="low")
    args = ap.parse_args()
    release = json.loads(args.release.read_bytes())
    items = [i for i in release["items"] if i["operation"] == "revoke"]
    items.sort(key=lambda i: i["item_id"])
    conditions = args.condition.split(",")
    cond_rows = {}
    for condition in conditions:
        if condition not in CONDITIONS:
            raise ValueError(condition)
        rows_path = args.out / f"rows_{args.backend}__{condition}.json"
        cond_rows[condition] = load(rows_path, {})
    run_local(args, items, cond_rows)
    for condition in conditions:
        args.condition = condition
        summarize(cond_rows[condition], args, items)


if __name__ == "__main__":
    main()
