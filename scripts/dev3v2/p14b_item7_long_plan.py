#!/usr/bin/env python3
"""Queue item 7: construct >8K-token revoke/revise candidates from unused PIPPA.

Uses core3 construction pipeline, excludes all sources used by dev3/demo/core3/
content-extra/sealed-300, and prefilters built items to Qwen-tokenized length
> 8192 (messages through probe).  Targets 50 revoke + 42 revise candidates to
allow for generation/judge rejection before topping up to 60 each.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts.dev3v2 import p14b_core3 as C
from scripts.dev3v2.p14b_content_extra import used_sources
from scripts.dev3v2.p14b_sealed300_plan import sealed_ids
from seahaze.reset.fresh_source import _messages

SEED = "20261215-long8k"
TARGETS = {"revoke": 50, "revise": 42}


def all_used():
    used = set(used_sources())
    for rel in ("runs/p14b/core3/scale1/items_private.json",
                "runs/p14b/content_style/core3_content_extra/items_private.json"):
        p = C.ROOT / rel
        if p.exists():
            data = json.loads(p.read_bytes())
            used.update(i["base_id"] for i in data if "base_id" in i)
    used.update(sealed_ids())
    return used


def token_len(tokenizer, item):
    idx = item["positions"]["probe_message_index"]
    msgs = item["messages"][:idx + 1]
    ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                        enable_thinking=False, return_dict=False)
    return len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=C.PIPPA)
    args = ap.parse_args()
    run = args.out
    run.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (run / "items_private.json").exists():
        raise FileExistsError("item7 long plan already exists")
    ids = json.loads((C.ROOT / "runs/p14b/core3/scale1/eligible_private.json").read_bytes())["ids"]
    used = all_used()
    pool = [sid for sid in ids if sid not in used]
    offsets = C.source_offsets(args.source)
    # approximate source size by character length, scan unused pool
    sized, failures = [], []
    with args.source.open("rb") as handle:
        for sid in pool:
            handle.seek(offsets[int(sid.split("|")[1])])
            rec = json.loads(handle.readline())
            try:
                ms = [{"role": m["role"], "content": m["content"]} for m in _messages(rec)]
            except Exception as exc:  # noqa: BLE001
                failures.append({"reason": type(exc).__name__})
                continue
            sized.append((sum(len(m["content"]) for m in ms), sid, ms))
    sized.sort(key=lambda x: (-x[0], x[1]))
    phrases = json.loads(C.PHRASES.read_bytes())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.QWEN), local_files_only=True)
    rng = random.Random(int.from_bytes(C.rank(SEED, "order"), "big"))
    target_ops = [op for op, n in TARGETS.items() for _ in range(n)]
    rng.shuffle(target_ops)
    kinds = {"revoke": C.kinds_for("revoke"), "revise": C.kinds_for("revise")}
    rcounts = (1, 4, 8)
    items, records, sources = [], {}, {}
    rejected_short = 0
    rejected_construct = Counter()
    for rank_i, (_, sid, ms) in enumerate(sized):
        got = Counter(i["operation"] for i in items)
        pending = [op for op in target_ops if got[op] < TARGETS[op]]
        if not pending:
            break
        op = next((o for o in pending if got[o] < TARGETS[o]), pending[0])
        # pick operation with largest remaining deficit deterministically
        op = max(TARGETS, key=lambda o: (TARGETS[o] - got[o], -len(items)))
        kind = kinds[op][len(items) % len(kinds[op])]
        r_count = rcounts[len(items) % 3]
        assignment = {"source_id": sid, "reset_type": kind, "operation": op,
                      "r_count": r_count,
                      "event_seed": int.from_bytes(C.rank(SEED, sid), "big") % (2**63)}
        try:
            if not C.has_fresh_turn_boundaries(ms):
                rejected_construct["boundaries"] += 1
                continue
            events = C.plan_events(assignment, phrases)
            item, recs = C.build_item(sid, ms, assignment, events, {"qwen": tok}, len(items) + 1)
            length = token_len(tok, item)
        except Exception as exc:  # noqa: BLE001
            rejected_construct[type(exc).__name__] += 1
            continue
        if length <= 8192:
            rejected_short += 1
            continue
        number = len(items) + 1
        item_id = f"coreL|{number:04d}|{sid}|R{r_count}|{op}"
        item["item_id"] = item_id
        item["token_len_qwen"] = length
        items.append(item)
        records[item_id] = recs
        sources[sid] = ms
        print(json.dumps({"phase": "item7_plan", "items": len(items),
                          "counts": dict(Counter(i["operation"] for i in items))}), flush=True)
    C.private_write(run / "items_private.json", items)
    C.private_write(run / "records_private.json", records)
    C.private_write(run / "sources_private.json", sources)
    bins = {"<4K": 0, "4-8K": 0, "8-16K": 0, ">=16K": 0}
    for i in items:
        b = "<4K" if i["token_len_qwen"] < 4096 else "4-8K" if i["token_len_qwen"] < 8192 else "8-16K" if i["token_len_qwen"] < 16384 else ">=16K"
        bins[b] += 1
    summary = {"stage": "item7_long_plan", "items": len(items),
               "operations": dict(Counter(i["operation"] for i in items)),
               "bins": bins, "pool": len(pool), "scanned": len(sized),
               "rejected_short": rejected_short,
               "rejected_construct": dict(rejected_construct),
               "distinct_sources": len({i["base_id"] for i in items}),
               "min_len": min((i["token_len_qwen"] for i in items), default=None),
               "max_len": max((i["token_len_qwen"] for i in items), default=None)}
    C.dump(run / "plan_private.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
