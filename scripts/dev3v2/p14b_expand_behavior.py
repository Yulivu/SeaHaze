#!/usr/bin/env python3
"""Task 3: prompt-only behavior (none / replay / reminder) for Qwen/Gemma/Mistral.

Runs on the expanded benchmark (or on probe releases) with native token ids fed
to vLLM via TokensPrompt.  In particular Mistral uses the same native-token
path as the Task-1 fix (reset_mistral_tokenization.prepare_messages +
TokensPrompt), avoiding the text round-trip mismatch; Qwen uses the same
preparer as the core3 HF backend; Gemma uses its chat template with
enable_thinking=False.  Greedy decoding, seed 20261212, max_new 256.
Never prints question or reply text; rows are checkpointed per batch.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from collections import Counter
from pathlib import Path

from scripts.dev3v2.p14b_core3 import MISTRAL, QWEN
from scripts.dev3v2.p14b_prompt_rescue import reminder_messages
from scripts.reset_p13_backend import replay_messages

GEMMA = ("/data/Research/models/gemma-4-31b-it/"
         "842da3794eaa0b77d5f08bae87a17459d91ff475")
MODELS = {"qwen": QWEN, "mistral": MISTRAL, "gemma": GEMMA}
CONDITIONS = ("none", "replay", "reminder")


def load(path, default=None):
    path = Path(path)
    return json.loads(path.read_bytes()) if path.exists() else default


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def native_ids(tokenizer, messages, family):
    if family == "mistral":
        from scripts import reset_mistral_tokenization
        prepared = reset_mistral_tokenization.prepare_messages(
            tokenizer, messages, target_index=None, preserve_thinking=False)
        return list(prepared["full_ids"])
    if family == "qwen":
        from scripts import reset_p4_main as p4
        prepared = p4.s17._prepare_messages(
            tokenizer, messages, target_index=None, preserve_thinking=False)
        return list(prepared["full_ids"])
    if family == "gemma":
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        return list(ids)
    raise ValueError(family)


def messages_for(item, condition):
    if condition == "none":
        return copy.deepcopy(item["messages"])
    if condition == "replay":
        return replay_messages(item, False)
    if condition == "reminder":
        return reminder_messages(item)
    raise ValueError(condition)


def spec_for(item):
    from seahaze.reset.evaluation import setting_spec_from_dict
    if isinstance(item.get("probe"), dict) and "sibling_setting_id" in item["probe"]:
        pm = item["probe"]
        return setting_spec_from_dict({
            "setting_id": pm["sibling_setting_id"],
            "reset_type": pm["sibling_reset_type"],
            "operation": pm["kind"],
            "ambiguity": "L0",
            "check_kind": pm["check_kind"],
            "old_value": pm["old_value"],
            "new_value": None,
            "probe": pm["probe"],
        })
    return setting_spec_from_dict(item["setting"])


def summarize(rows_by_cond, family):
    summary = {"stage": "expand_behavior_done", "family": family, "conditions": {}}
    for cond, rows in sorted(rows_by_cond.items()):
        groups = {}
        for row in rows.values():
            for key in ("all", f'{row.get("reset_type")}:{row.get("operation")}',
                        f'probe:{row.get("probe_kind")}' if row.get("probe_kind") else None):
                if key is None:
                    continue
                b = groups.setdefault(key, {"n": 0, "pass": 0, "valid": 0,
                                            "invalid": 0, "truncated": 0})
                b["n"] += 1
                b["pass"] += int(bool(row.get("gated")))
                b["valid"] += int(bool(row.get("valid")))
                b["invalid"] += int(not bool(row.get("valid")))
                b["truncated"] += int(bool(row.get("truncated")))
        summary["conditions"][cond] = groups
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path,
                    default=Path("runs/p14b/expand/release_private.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/expand/behavior"))
    ap.add_argument("--family", choices=("qwen", "gemma", "mistral"), required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--conditions", default="none,replay,reminder")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--utilization", type=float, default=0.50)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    for condition in conditions:
        if condition not in CONDITIONS:
            raise ValueError(condition)
    release = load(args.release)
    if not release:
        raise FileNotFoundError(args.release)
    raw_items = release["items"] if isinstance(release, dict) else release
    items = sorted(raw_items, key=lambda x: x["item_id"])
    if args.limit:
        items = items[:args.limit]
    out = args.out / args.family
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_by_cond = {c: load(out / f"rows_{c}.json", {}) for c in conditions}
    for c in conditions:
        if not isinstance(rows_by_cond[c], dict):
            rows_by_cond[c] = {}

    # Validate native tokenizer preparation on every item before touching GPU.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODELS[args.family], local_files_only=True)
    if args.validate_only:
        counts = Counter()
        for item in items:
            for cond in conditions:
                msgs = messages_for(item, cond)
                ids = native_ids(tokenizer, msgs, args.family)
                counts["jobs"] += 1
                counts["max_tokens"] = max(counts["max_tokens"], len(ids))
        print(json.dumps({"stage": "expand_behavior_validate", "family": args.family,
                          "jobs": counts["jobs"], "max_input_tokens": counts["max_tokens"]}),
              flush=True)
        return

    pending = {c: [it for it in items if it["item_id"] not in rows_by_cond[c]]
               for c in conditions}
    total_pending = sum(len(v) for v in pending.values())
    print(json.dumps({"stage": "expand_behavior_start", "family": args.family,
                      "items": len(items), "conditions": conditions,
                      "pending": total_pending}), flush=True)
    if total_pending:
        from vllm import LLM, SamplingParams, TokensPrompt
        from seahaze.reset.checks import score_reply
        from scripts.reset_fresh_generate_stage import MemoryGuard
        from scripts.reset_p11_a_dev import ensure_gpu_headroom

        guard = MemoryGuard(str(args.gpu))
        guard.thread.start()
        try:
            ensure_gpu_headroom(str(args.gpu))
            llm = LLM(
                model=str(MODELS[args.family]),
                dtype="bfloat16",
                gpu_memory_utilization=args.utilization,
                max_num_seqs=args.max_num_seqs,
                max_model_len=args.max_model_len,
            )
            for condition in conditions:
                todo = pending[condition]
                if not todo:
                    continue
                rows = rows_by_cond[condition]
                done = 0
                for start in range(0, len(todo), args.batch):
                    chunk = todo[start:start + args.batch]
                    ensure_gpu_headroom(str(args.gpu))
                    prompts, metas = [], []
                    for item in chunk:
                        msgs = messages_for(item, condition)
                        ids = native_ids(tokenizer, msgs, args.family)
                        prompts.append(TokensPrompt(prompt_token_ids=ids))
                        metas.append((item, len(ids)))
                    params = SamplingParams(temperature=0, max_tokens=args.max_new_tokens,
                                            seed=20261212)
                    outs = llm.generate(prompts, params)
                    for (item, in_tokens), req in zip(metas, outs, strict=True):
                        comp = req.outputs[0]
                        reply = str(comp.text)
                        score = score_reply(reply, spec_for(item))
                        token_ids = list(getattr(comp, "token_ids", []) or [])
                        status = str(getattr(comp, "finish_reason", None) or "ok")
                        row = {
                            "item_id": item["item_id"],
                            "base_id": item.get("base_id"),
                            "model": args.family, "condition": condition,
                            "reset_type": item.get("reset_type"),
                            "operation": item.get("operation"),
                            "r_count": item.get("r_count"),
                            "reply": reply,
                            "gated": bool(score.gated_correct),
                            "raw": bool(score.raw_correct),
                            "valid": bool(score.valid),
                            "old_match": bool(score.old_match),
                            "new_match": bool(score.new_match),
                            "invalid_reason": score.invalid_reason,
                            "input_tokens": int(in_tokens),
                            "output_tokens": len(token_ids),
                            "max_new_tokens": args.max_new_tokens,
                            "provider_status": status,
                            "truncated": bool(status == "length"
                                              or len(token_ids) >= args.max_new_tokens),
                            "native_tokens": True,
                            "chat_template_thinking": False,
                        }
                        if isinstance(item.get("probe"), dict):
                            pm = item["probe"]
                            row.update({
                                "source_item_id": pm["source_item_id"],
                                "probe_kind": pm["kind"],
                                "sibling_setting_id": pm["sibling_setting_id"],
                                "sibling_reset_type": pm["sibling_reset_type"],
                                "source_operation": item["operation"],
                                "source_reset_type": item["reset_type"],
                            })
                        rows[item["item_id"]] = row
                    dump(out / f"rows_{condition}.json", rows)
                    done = min(start + len(chunk), len(todo))
                    if done % 64 < args.batch or done == len(todo):
                        print(json.dumps({"stage": "expand_behavior", "family": args.family,
                                          "condition": condition, "done": done,
                                          "total": len(todo)}), flush=True)
            del llm
        finally:
            guard.stop.set()
    summary = summarize(rows_by_cond, args.family)
    dump(out / "summary.json", summary)
    print(json.dumps({"stage": "expand_behavior_done", "family": args.family,
                      "rows": {c: len(rows_by_cond[c]) for c in conditions},
                      "pass": {c: sum(int(r.get("gated")) for r in rows_by_cond[c].values())
                               for c in conditions}}), flush=True)


if __name__ == "__main__":
    main()
