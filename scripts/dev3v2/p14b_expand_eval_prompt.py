#!/usr/bin/env python3
"""Task 3 one-shot evaluation: prompt-only conditions on new items.

Runs ``none / replay / reminder`` for Qwen and Mistral on the same 3460 rows
(2077 new changed + 1383 new-history keep probes).  ``replay`` and
``reminder`` use the top-1 online-chain (old, update) position; items with no
valid chain fall back to the exact ``none`` row.  Native token ids are fed to
vLLM through TokensPrompt (same fixed path as the Task-1 Mistral fix).
Never prints question or reply text; private rows stay under ``--out``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from scripts.dev3v2.p14b_core3 import MISTRAL, QWEN
from scripts.dev3v2.p14b_expand_eval_common import (
    PROMPT_CONDITIONS, TIERS, dump, load, load_eval_items,
    prompt_condition_messages, row_meta, score_reply_row, select_eval_items,
)

MODELS = {"qwen": QWEN, "mistral": MISTRAL}


def native_ids(tokenizer, messages, family):
    if family == "mistral":
        from scripts import reset_mistral_tokenization
        prepared = reset_mistral_tokenization.prepare_messages(
            tokenizer, messages, target_index=None, preserve_thinking=False)
        return list(prepared["full_ids"])
    from scripts import reset_p4_main as p4
    prepared = p4.s17._prepare_messages(
        tokenizer, messages, target_index=None, preserve_thinking=False)
    return list(prepared["full_ids"])


def summarize(rows_by_cond, family):
    summary = {"stage": "expand_eval_prompt_done", "family": family, "conditions": {}}
    for cond, rows in sorted(rows_by_cond.items()):
        groups = {}
        for row in rows.values():
            for key in ("all", f'{row.get("scope")}:{row.get("reset_type")}:{row.get("operation")}',
                        f'{row.get("scope")}:probe:{row.get("probe_kind")}'
                        if row.get("probe_kind") else None):
                if key is None:
                    continue
                bucket = groups.setdefault(key, {"n": 0, "pass": 0, "valid": 0})
                bucket["n"] += 1
                bucket["pass"] += int(bool(row.get("gated")))
                bucket["valid"] += int(bool(row.get("valid")))
        summary["conditions"][cond] = groups
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", type=Path,
                    default=Path("runs/p14b/expand/release_new_private.json"))
    ap.add_argument("--probes", type=Path,
                    default=Path("runs/p14b/expand/probes/keep_probes_private.json"))
    ap.add_argument("--details", type=Path,
                    default=Path("runs/p14b/expand/online_chain/details_private.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/expand/eval_new/prompt"))
    ap.add_argument("--family", choices=("qwen", "mistral"), required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--conditions", default="none,replay,reminder")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--utilization", type=float, default=0.50)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--tier", choices=TIERS, default="all")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    for condition in conditions:
        if condition not in PROMPT_CONDITIONS:
            raise ValueError(condition)
    items = load_eval_items(args.release, args.probes, args.details)
    items = select_eval_items(items, args.tier)
    items.sort(key=lambda x: x["item_id"])
    if args.limit:
        items = items[:args.limit]
    out = args.out / args.family
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_by_cond = {c: load(out / f"rows_{c}.json", {}) or {} for c in PROMPT_CONDITIONS}
    for c in PROMPT_CONDITIONS:
        if not isinstance(rows_by_cond[c], dict):
            rows_by_cond[c] = {}

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODELS[args.family], local_files_only=True)
    if args.validate_only:
        counts = {"jobs": 0, "max_tokens": 0, "fallback_no_chain": 0}
        for item in items:
            for cond in conditions:
                msgs, fallback = prompt_condition_messages(item, cond)
                ids = native_ids(tokenizer, msgs, args.family)
                counts["jobs"] += 1
                counts["max_tokens"] = max(counts["max_tokens"], len(ids))
                counts["fallback_no_chain"] += int(fallback)
        print(json.dumps({"stage": "expand_eval_prompt_validate",
                          "family": args.family, "tier": args.tier,
                          **counts}), flush=True)
        return

    # Exact no-chain fallback to the already produced ``none`` row.  We
    # process conditions in order and build each pending list just before it
    # runs, so ``none`` (typically first) is complete before copying fallback.
    print(json.dumps({"stage": "expand_eval_prompt_loaded", "family": args.family,
                      "tier": args.tier, "items": len(items),
                      "conditions": conditions,
                      "existing_rows": {c: len(rows_by_cond[c]) for c in PROMPT_CONDITIONS}}),
          flush=True)
    llm = None
    guard = None
    try:
        for condition in conditions:
            rows = rows_by_cond[condition]
            if condition != "none":
                copied_cond = 0
                none_rows = rows_by_cond["none"]
                for item in items:
                    iid = item["item_id"]
                    if iid in rows:
                        continue
                    if item["top_link"] is None and iid in none_rows:
                        fallback_row = copy.deepcopy(none_rows[iid])
                        fallback_row.update({
                            "condition": condition,
                            "fallback_no_chain": True,
                            "position_source": "none_fallback",
                        })
                        rows[iid] = fallback_row
                        copied_cond += 1
                if copied_cond:
                    dump(out / f"rows_{condition}.json", rows)
                    print(json.dumps({"stage": "expand_eval_prompt_fallback",
                                      "family": args.family, "condition": condition,
                                      "copied": copied_cond}), flush=True)
            todo = [item for item in items if item["item_id"] not in rows]
            print(json.dumps({"stage": "expand_eval_prompt_condition_start",
                              "family": args.family, "condition": condition,
                              "pending": len(todo)}), flush=True)
            if not todo:
                continue
            if llm is None:
                from vllm import LLM, SamplingParams, TokensPrompt
                from scripts.reset_p11_a_dev import ensure_gpu_headroom
                from scripts.reset_fresh_generate_stage import MemoryGuard

                guard = MemoryGuard(str(args.gpu))
                guard.thread.start()
                ensure_gpu_headroom(str(args.gpu))
                llm = LLM(
                    model=str(MODELS[args.family]),
                    dtype="bfloat16",
                    gpu_memory_utilization=args.utilization,
                    max_num_seqs=args.max_num_seqs,
                    max_model_len=args.max_model_len,
                )
                ensure_gpu_headroom(str(args.gpu))
            for start in range(0, len(todo), args.batch):
                chunk = todo[start:start + args.batch]
                ensure_gpu_headroom(str(args.gpu))
                prompts, metas = [], []
                for item in chunk:
                    msgs, fallback = prompt_condition_messages(item, condition)
                    ids = native_ids(tokenizer, msgs, args.family)
                    prompts.append(TokensPrompt(prompt_token_ids=ids))
                    metas.append((item, len(ids), fallback))
                params = SamplingParams(temperature=0, max_tokens=args.max_new_tokens,
                                        seed=20261212)
                outs = llm.generate(prompts, params)
                for (item, in_tokens, fallback), req in zip(metas, outs, strict=True):
                    comp = req.outputs[0]
                    reply = str(comp.text)
                    token_ids = list(getattr(comp, "token_ids", []) or [])
                    status = str(getattr(comp, "finish_reason", None) or "ok")
                    row = row_meta(item, args.family, condition)
                    row.update(score_reply_row(item, reply))
                    row.update({
                        "reply": reply,
                        "fallback_no_chain": bool(fallback),
                        "position_source": (
                            "none" if condition == "none"
                            else ("chain_top1" if not fallback else "none_fallback")),
                        "input_tokens": int(in_tokens),
                        "output_tokens": len(token_ids),
                        "max_new_tokens": args.max_new_tokens,
                        "provider_status": status,
                        "truncated": bool(status == "length"
                                          or len(token_ids) >= args.max_new_tokens),
                        "native_tokens": True,
                        "chat_template_thinking": False,
                    })
                    rows[item["item_id"]] = row
                dump(out / f"rows_{condition}.json", rows)
                done = min(start + len(chunk), len(todo))
                if done % 64 < args.batch or done == len(todo):
                    print(json.dumps({"stage": "expand_eval_prompt",
                                      "family": args.family, "condition": condition,
                                      "done": done, "total": len(todo)}), flush=True)
        if llm is not None:
            del llm
    finally:
        if guard is not None:
            guard.stop.set()
    summary = summarize(rows_by_cond, args.family)
    dump(out / "summary.json", summary)
    print(json.dumps({"stage": "expand_eval_prompt_done", "family": args.family,
                      "rows": {c: len(rows_by_cond[c]) for c in PROMPT_CONDITIONS},
                      "pass": {c: sum(int(r.get("gated")) for r in rows_by_cond[c].values())
                               for c in PROMPT_CONDITIONS}}, flush=True))


if __name__ == "__main__":
    main()
