#!/usr/bin/env python3
"""P14b extra item 2: swap the answering model on the dev3 changed-item batch.

Runs the same 173 dev3 revoke/revise items with no intervention and with the
prompt chosen from extra item 1 (reminder or valid_list).  Supports:
  gemma    -- local Gemma-4-31B-it already on the machine (vLLM)
  gpt_oss  -- downloaded openai/gpt-oss-120b (vLLM)
  api      -- previously used closed API (cc-switch provider, model gpt-6-luna)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scripts.dev3v2.p14b_prompt_rescue import reminder_messages, valid_list_messages
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

GEMMA = "/data/Research/models/gemma-4-31b-it/842da3794eaa0b77d5f08bae87a17459d91ff475"
GPT_OSS = Path("/tmp/gpt_oss_path.txt")
CONDITIONS = ("none", "reminder", "valid_list")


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
    if condition == "reminder":
        return reminder_messages(item)
    if condition == "valid_list":
        return valid_list_messages(item)
    raise ValueError(condition)


def row_for(item, condition, reply, extra=None):
    score = score_reply(reply, setting_spec_from_dict(item["setting"]))
    row = {"item_id": item["item_id"], "condition": condition,
           "operation": item["operation"], "r_count": item["r_count"], "reply": reply,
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
    else:
        model = GPT_OSS.read_text().strip()
        template_kwargs = ({"reasoning_effort": args.gpt_oss_reasoning}
                           if args.gpt_oss_reasoning else {})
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
            outs = provider.generate(jobs, max_new_tokens=args.max_new_tokens,
                                     seed=20261212, temperature=0)
            for item, out in zip(chunk, outs, strict=True):
                rows[item["item_id"]] = row_for(item, condition, out.text,
                                                {"output_tokens": out.output_tokens,
                                                 "provider_status": out.provider_status})
            dump(args.out / f"rows_{args.backend}__{condition}.json", rows)
            done = min(start + len(chunk), len(todo))
            print(json.dumps({"stage": "swap_local", "backend": args.backend,
                              "condition": condition, "done": done,
                              "total": len(todo)}), flush=True)


def run_api(args, items, rows):
    from seahaze.reset.api import OpenAICompatibleProvider, ProviderConfig

    config = ProviderConfig.from_cc_switch(model=args.api_model,
                                           provider_name=args.provider)
    provider = OpenAICompatibleProvider(config)
    pending = [i for i in items
               if i["item_id"] not in rows or "error" in rows.get(i["item_id"], {})]

    def one(item):
        messages = messages_for(item, args.condition)
        last = None
        for attempt in range(6):
            try:
                return item, provider.complete(messages, max_new_tokens=args.max_new_tokens), None
            except Exception as error:  # network / rate limits
                last = error
                time.sleep(5 * (attempt + 1) if "429" in str(error) else 2 + 3 * attempt)
        return item, None, f"{type(last).__name__}: {str(last)[:120]}"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, item) for item in pending]
        for number, future in enumerate(as_completed(futures), 1):
            item, result, error = future.result()
            if error:
                rows[item["item_id"]] = {"item_id": item["item_id"],
                                         "condition": args.condition,
                                         "operation": item["operation"],
                                         "error": error}
            else:
                rows[item["item_id"]] = row_for(
                    item, args.condition, result.text,
                    {"input_tokens": result.input_tokens,
                     "output_tokens": result.output_tokens,
                     "provider_status": result.provider_status})
            if number % 5 == 0 or number == len(pending):
                dump(args.out / f"rows_{args.backend}__{args.condition}.json", rows)
                print(json.dumps({"stage": "swap_api", "backend": args.backend,
                                  "condition": args.condition, "done": number,
                                  "total": len(pending)}), flush=True)


def summarize(rows, args, items):
    groups = {}
    for row in rows.values():
        if "error" in row:
            key = "error"
            b = groups.setdefault(key, {"n": 0})
            b["n"] += 1
            continue
        for key in ("all", f'{row["operation"]}'):
            b = groups.setdefault(key, {"n": 0, "pass": 0, "old": 0, "invalid": 0})
            b["n"] += 1
            b["pass"] += int(row.get("gated", False))
            b["old"] += int(row.get("old_match", False))
            b["invalid"] += int(not row.get("valid", False))
    payload = {"stage": "swap_done", "backend": args.backend, "condition": args.condition,
               "groups": groups}
    dump(args.out / f"summary_{args.backend}__{args.condition}.json", payload)
    print(json.dumps(payload), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backend", choices=("gemma", "gpt_oss", "api"), required=True)
    ap.add_argument("--condition", default="none", help="condition or comma-separated list")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--utilization", type=float, default=0.60)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpt-oss-reasoning", default="low",
                    help="gpt-oss reasoning_effort (low/medium/high or empty)")
    ap.add_argument("--api-model", default="gpt-6-luna")
    ap.add_argument("--provider", default="OpenAI API")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    release = json.loads(args.release.read_bytes())
    items = [i for i in release["items"] if i["operation"] in ("revoke", "revise")]
    items.sort(key=lambda i: i["item_id"])
    if args.limit:
        items = items[:args.limit]
    conditions = args.condition.split(",")
    cond_rows = {}
    for condition in conditions:
        if condition not in CONDITIONS:
            raise ValueError(condition)
        rows_path = args.out / f"rows_{args.backend}__{condition}.json"
        cond_rows[condition] = load(rows_path, {})
    if args.backend == "api":
        for condition in conditions:
            args.condition = condition
            run_api(args, items, cond_rows[condition])
    else:
        run_local(args, items, cond_rows)
    for condition in conditions:
        args.condition = condition
        summarize(cond_rows[condition], args, items)


if __name__ == "__main__":
    main()
