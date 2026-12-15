#!/usr/bin/env python3
"""Post-hoc Mistral prompt-row fix for sealed evaluation.

Root cause: the original sealed prompt phase rendered Mistral messages with
``apply_chat_template(tokenize=False)`` and passed text to vLLM.  Mistral's
chat backend warns that this round-trip is unsafe; Mistral condition rows in
core3/attention were produced with native token ids and ``enable_thinking=False``.
This script re-runs only Mistral prompt rows (none/replay/reminder main and
none/replay keep) using native token ids produced by
``reset_mistral_tokenization.prepare_messages`` and feeds those exact token ids
to vLLM via ``TokensPrompt``.  Old rows/results are never overwritten and no
sealed question/reply text is printed.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
from pathlib import Path

from scripts.dev3v2 import p14b_sealed_eval as E
from scripts.dev3v2.p14b_core3 import MISTRAL
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

DEFAULT_OUT = Path("runs/p14b/sealed_mistral_fix")


def load(path: Path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def dump(path: Path, value, mode=0o700):
    path.parent.mkdir(parents=True, exist_ok=True, mode=mode)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def native_ids(tokenizer, messages):
    from scripts import reset_mistral_tokenization

    prepared = reset_mistral_tokenization.prepare_messages(
        tokenizer, messages, target_index=None, preserve_thinking=False,
    )
    return prepared["full_ids"]


def make_provider(gpu_util):
    from vllm import LLM

    return LLM(
        model=str(MISTRAL),
        dtype="bfloat16",
        gpu_memory_utilization=gpu_util,
        max_num_seqs=16,
        max_model_len=40960,
    )


def generate_native(llm, tokenizer, items, *, batch=16):
    """items: list of (messages, max_new). Returns (text, out_tokens, status, in_tokens)."""
    from vllm import SamplingParams, TokensPrompt

    out = []
    for start in range(0, len(items), batch):
        chunk = items[start:start + batch]
        prompts = []
        in_counts = []
        for messages, _ in chunk:
            ids = list(native_ids(tokenizer, messages))
            in_counts.append(len(ids))
            prompts.append(TokensPrompt(prompt_token_ids=ids))
        max_new = max(int(m[1]) for m in chunk)
        params = SamplingParams(temperature=0, max_tokens=max_new, seed=20261212)
        req_out = llm.generate(prompts, params)
        for in_tokens, req in zip(in_counts, req_out, strict=True):
            comp = req.outputs[0]
            text = str(comp.text)
            token_ids = list(getattr(comp, "token_ids", []) or [])
            status = str(getattr(comp, "finish_reason", None) or "ok")
            out.append((text, len(token_ids), status, in_tokens))
    return out


def validate_core3(args):
    """Compare fixed native-token vLLM generation against saved core3 Mistral rows."""
    from transformers import AutoTokenizer

    from scripts.dev3v2.p14b_prompt_rescue import reminder_messages
    from scripts.reset_p13_backend import replay_messages
    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict

    release = load(Path("runs/p14b/core3/scale1/release_private.json"))
    items = [i for i in release["items"] if i["operation"] in ("revoke", "revise")]
    items = items[:args.limit] if args.limit else items
    tokenizer = AutoTokenizer.from_pretrained(str(MISTRAL), local_files_only=True)
    llm = make_provider(args.gpu_utilization)
    # conditions none and replay-update exist in core3 behavior for both ops
    jobs, meta = [], []
    for item in items:
        for cond, msgs in (("none", item["messages"]),
                           ("replay-update", replay_messages(item, False))):
            old_path = Path(f"runs/p14b/core3/scale1/behavior/mistral/{item['item_id']}__{cond}.json")
            if not old_path.exists():
                continue
            jobs.append((msgs, 256))
            meta.append((item, cond, old_path))
    outs = generate_native(llm, tokenizer, jobs, batch=args.batch)
    rows = []
    exact = 0
    for (item, cond, old_path), (text, out_tokens, status, in_tokens) in zip(meta, outs, strict=True):
        old = load(old_path)
        score = score_reply(text, setting_spec_from_dict(item["setting"]))
        same = (str(old.get("reply")) == text)
        exact += int(same)
        rows.append({
            "item_id": item["item_id"], "condition": cond,
            "gated": bool(score.gated_correct), "old_gated": bool(old.get("gated")),
            "valid": bool(score.valid), "old_valid": bool(old.get("valid")),
            "exact_reply_match": same, "output_tokens": out_tokens,
            "input_tokens": in_tokens,
        })
    summary = {
        "stage": "mistral_native_validate_core3", "n": len(rows),
        "exact_reply_match": exact,
        "gated_agree": sum(r["gated"] == r["old_gated"] for r in rows),
        "gated_new": sum(r["gated"] for r in rows),
        "gated_old": sum(r["old_gated"] for r in rows),
        "valid_new": sum(r["valid"] for r in rows),
        "valid_old": sum(r["old_valid"] for r in rows),
    }
    print(json.dumps(summary), flush=True)
    if args.out:
        dump(args.out / "validate_core3_summary.json", summary)


def sealed_fix(args):
    from transformers import AutoTokenizer
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom

    release = load(E.SEALED_RELEASE)
    keeps = E.keep_items()
    chained = load(E.CHAINED)
    strongest = E.strongest_map(E.FREEZE)
    units = E.prompt_units("mistral", release, keeps, chained, strongest)
    out_path = args.out / "rows.json"
    rows = load(out_path, {})
    summary_path = args.out / "summary.json"
    guard = MemoryGuard(str(args.gpu))
    guard.thread.start()
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(MISTRAL), local_files_only=True)
        llm = make_provider(args.gpu_utilization)
        pending = []
        for unit_index, (setname, mode, item, eff, linked, cond) in enumerate(units):
            if args.shard_count > 1 and unit_index % args.shard_count != args.shard_index:
                continue
            row_path = E.row_path(args.out, "mistral", setname, mode, item["item_id"], cond)
            key = f"{setname}::{mode}::{item['item_id']}::{cond}"
            if key in rows:
                continue
            msgs = E.messages_for(eff, cond, linked)
            pending.append((key, setname, mode, item, eff, linked, cond, msgs, row_path))
        total = len(units)
        done = len(rows)
        print(json.dumps({"stage": "mistral_fix_units", "units_total": total,
                          "shard_index": args.shard_index, "shard_count": args.shard_count,
                          "shard_pending": len(pending), "resumed_rows": done}), flush=True)
        print(json.dumps({"stage": "mistral_fix_start", "units": total,
                          "already": done, "todo": len(pending)}), flush=True)
        for start in range(0, len(pending), args.batch):
            chunk = pending[start:start + args.batch]
            ensure_gpu_headroom(str(args.gpu))
            jobs = [(x[7], 256) for x in chunk]
            outs = generate_native(llm, tokenizer, jobs, batch=args.batch)
            for (key, setname, mode, item, eff, linked, cond, msgs, row_path), \
                    (text, out_tokens, status, in_tokens) in zip(chunk, outs, strict=True):
                is_probe = setname == "keep"
                score = score_reply(text, E.spec_for(item, is_probe))
                row = {
                    "item_id": item["item_id"], "base_id": item["base_id"],
                    "model": "mistral", "set": setname, "mode": mode, "method": cond,
                    "condition": cond, "operation": item["operation"],
                    "reset_type": item["reset_type"], "r_count": item["r_count"],
                    "positions": eff["positions"], "chained_link": eff.get("chained_link"),
                    "linked": linked, "no_link_fallback": bool(mode == "chained" and not linked),
                    "reply": text, "gated": bool(score.gated_correct),
                    "raw": bool(score.raw_correct), "valid": bool(score.valid),
                    "old_match": bool(score.old_match), "new_match": bool(score.new_match),
                    "invalid_reason": score.invalid_reason,
                    "input_tokens": int(in_tokens), "output_tokens": int(out_tokens),
                    "max_new_tokens": 256, "provider_status": status,
                    "truncated": bool(status == "length" or int(out_tokens) >= 256),
                    "fix": {
                        "native_mistral_token_ids": True,
                        "enable_thinking": False,
                        "preserve_thinking": False,
                        "path": "vllm_TokensPrompt",
                    },
                }
                if is_probe:
                    pm = item["probe"]
                    row.update({
                        "source_item_id": pm["source_item_id"],
                        "probe_kind": pm["kind"],
                        "sibling_reset_type": pm["sibling_reset_type"],
                        "source_operation": item["operation"],
                        "source_reset_type": item["reset_type"],
                    })
                dump(row_path, row)
                rows[key] = row
            done += len(chunk)
            dump(out_path, rows)
            print(json.dumps({"stage": "mistral_fix", "done": done, "total": total}), flush=True)
        summary = summarize_fix(rows, release, keeps)
        summary["stage"] = "mistral_fix_done"
        summary["utc"] = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
        dump(summary_path, summary)
        print(json.dumps({"stage": "mistral_fix_done", "rows": len(rows),
                          "summary_groups": len(summary.get("groups", {}))}), flush=True)
    finally:
        guard.stop.set()


def summarize_fix(rows, release, keeps):
    by_id = {i["item_id"]: i for i in release["items"]}
    by_keep = {i["item_id"]: i for i in keeps}
    groups = {}
    for key, row in rows.items():
        setname, mode, item_id, cond = key.split("::")
        item = (by_id if setname == "main" else by_keep)[item_id]
        for label, pred in (
            ("all", True),
            ("content_revoke", item["reset_type"] in E.CONTENT_TYPES and item["operation"] == "revoke"),
            ("revoke", item["operation"] == "revoke"),
            ("revise", item["operation"] == "revise"),
            ("content", item["reset_type"] in E.CONTENT_TYPES),
        ):
            if not pred:
                continue
            gk = f"{setname}:{mode}:{cond}:{label}"
            b = groups.setdefault(gk, {"n": 0, "pass": 0, "valid": 0, "invalid": 0, "truncated": 0})
            b["n"] += 1
            b["pass"] += int(bool(row["gated"]))
            b["valid"] += int(bool(row["valid"]))
            b["invalid"] += int(not bool(row["valid"]))
            b["truncated"] += int(bool(row["truncated"]))
    return {"stage": "mistral_fix_summary", "rows": len(rows), "groups": groups}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("validate_core3", "sealed_fix"), required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--gpu", default="1", help="physical GPU index for memory guard")
    ap.add_argument("--gpu-utilization", type=float, default=0.50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    args = ap.parse_args()
    if args.mode == "validate_core3":
        validate_core3(args)
    else:
        sealed_fix(args)


if __name__ == "__main__":
    main()
