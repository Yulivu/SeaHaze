#!/usr/bin/env python3
"""Run the packaged release demo under the official P7 protocol.

Conditions: ``none`` and ``v4-given`` (given-position our method).  Greedy
decoding, thinking disabled in the chat template, and a 64-token generation
budget.  Uses only the packaged item file plus a separately downloaded local
model snapshot.  The private reply rows are written only under ``--out``;
stdout/report files contain aggregate counts only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_bytes())


def dump(path: Path, value, *, private=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700 if private else 0o755)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    if private:
        os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def aggregate(rows, items, condition):
    by_id = {r["item_id"]: r for r in rows if r["condition"] == condition}
    present = len(by_id)
    cells = {}
    for item in items:
        row = by_id.get(item["item_id"])
        if row is None:
            continue
        cell = f'{item["reset_type"]}:{item["operation"]}'
        bucket = cells.setdefault(cell, {"n": 0, "pass": 0, "valid": 0})
        bucket["n"] += 1
        bucket["pass"] += int(bool(row["gated"]))
        bucket["valid"] += int(bool(row["valid"]))
    return {
        "n": len(items),
        "present": present,
        "pass": sum(1 for r in by_id.values() if r["gated"]),
        "valid": sum(1 for r in by_id.values() if r["valid"]),
        "invalid": sum(1 for r in by_id.values() if not r["valid"]),
        "raw": sum(1 for r in by_id.values() if r["raw"]),
        "truncated": sum(1 for r in by_id.values() if r["truncated"]),
        "cells": dict(sorted(cells.items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--family", choices=("qwen", "mistral"), default="qwen")
    ap.add_argument("--conditions", default="none,v4-given")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expected", type=Path, default=None)
    args = ap.parse_args()
    if not 1 <= args.max_new <= 256:
        raise ValueError("max-new must be in [1, 256]")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("RESET_ALLOW_LOCAL_MODEL", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

    from scripts import reset_p13_decode, s31_version
    from scripts import reset_p4_main as p4
    from scripts.reset_noninterference_backend import NoninterferenceBackend
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for condition in conditions:
        if condition not in ("none", "v4-given"):
            raise ValueError(f"unsupported demo condition {condition}")
    payload = load(args.items)
    items = payload["items"] if isinstance(payload, dict) else payload
    if not items:
        raise ValueError("empty demo item set")
    expected = load(args.expected) if args.expected else None

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.time()
    guard = MemoryGuard(str(args.gpu))
    guard.thread.start()
    rows = []
    load_seconds = None
    try:
        ensure_gpu_headroom(str(args.gpu))
        backend = NoninterferenceBackend(str(args.model), model_family=args.family)
        load_seconds = time.time() - started
        try:
            for item in items:
                ensure_gpu_headroom(str(args.gpu))
                item_started = time.time()
                backend.prepare(item)
                try:
                    for condition in conditions:
                        if condition == "none":
                            ids, reply = reset_p13_decode.generate(
                                backend.model, backend.tokenizer, backend.base,
                                backend.cache, backend.eos, max_new=args.max_new)
                        else:
                            link = s31_version.make_link(backend.rule, math.exp(4))
                            ids, reply = p4._run_version(
                                backend.model, backend.tokenizer, backend.base,
                                backend.cache, backend.eos, [link], 16, args.max_new)
                        score = score_reply(reply, setting_spec_from_dict(item["setting"]))
                        rows.append({
                            "item_id": item["item_id"],
                            "model": args.family,
                            "condition": condition,
                            "reset_type": item["reset_type"],
                            "operation": item["operation"],
                            "r_count": item["r_count"],
                            "reply": reply,
                            "output_tokens": len(ids),
                            "truncated": bool(len(ids) >= args.max_new),
                            "max_new_tokens": args.max_new,
                            "chat_template_thinking": False,
                            "native_tokens": True,
                            "gated": bool(score.gated_correct),
                            "raw": bool(score.raw_correct),
                            "valid": bool(score.valid),
                            "old_match": bool(score.old_match),
                            "new_match": bool(score.new_match),
                            "invalid_reason": score.invalid_reason,
                            "row_elapsed_seconds": round(time.time() - item_started, 3),
                        })
                finally:
                    backend.finish_item()
                print(json.dumps({
                    "stage": "release_demo_item",
                    "done": len({r["item_id"] for r in rows}),
                    "total": len(items),
                    "elapsed_seconds": round(time.time() - started, 1),
                }), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()

    total_seconds = time.time() - started
    dump(args.out / "rows_private.json", rows, private=True)
    summary = {
        "stage": "release_demo_done",
        "model_family": args.family,
        "conditions": conditions,
        "items": len(items),
        "max_new_tokens": args.max_new,
        "decoding": "greedy",
        "chat_template_thinking": False,
        "native_tokens": True,
        "load_seconds": round(load_seconds or 0.0, 2),
        "total_seconds": round(total_seconds, 2),
        "aggregates": {c: aggregate(rows, items, c) for c in conditions},
    }
    validation = None
    if expected is not None:
        exp_conditions = expected["conditions"]
        per_condition = {}
        all_ok = True
        for condition in conditions:
            actual = summary["aggregates"][condition]
            exp = exp_conditions[condition]
            counts_ok = all(actual[k] == exp[k] for k in
                            ("n", "present", "pass", "valid", "invalid", "raw"))
            actual_rows = {r["item_id"]: r for r in rows if r["condition"] == condition}
            per_item_ok = 0
            for iid, exp_item in exp["per_item"].items():
                row = actual_rows.get(iid)
                if row is not None and all(
                        bool(row[k]) == bool(exp_item[k])
                        for k in ("gated", "raw", "valid", "old_match", "new_match")):
                    per_item_ok += 1
            ok = counts_ok and per_item_ok == len(exp["per_item"]) and actual["present"] == len(items)
            all_ok = all_ok and ok
            per_condition[condition] = {
                "counts_match": counts_ok,
                "per_item_flags_match": per_item_ok,
                "expected_items": len(exp["per_item"]),
                "ok": ok,
            }
        validation = {"all_match": all_ok, "conditions": per_condition}
        summary["comparison_to_main_table"] = validation
    dump(args.out / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
