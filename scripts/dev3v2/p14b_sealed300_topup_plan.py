#!/usr/bin/env python3
"""Top-up sealed-300 candidates to restore 180 revoke / 120 revise quotas.

Use the same valid 152 sealed sources and core3 construction pipeline with
fresh event seeds and item IDs prefixed sealedT; never prints contents.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts.dev3v2 import p14b_core3 as C
from scripts.dev3v2.p14b_sealed300_plan import SEED, sealed_ids
from seahaze.reset.fresh_source import _messages

TARGETS = [("revoke", 20), ("revise", 15)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=C.PIPPA)
    args = ap.parse_args()
    run = args.out
    run.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (run / "items_private.json").exists():
        raise FileExistsError("sealed300 topup already exists")
    ids = sealed_ids()
    offsets = C.source_offsets(args.source)
    valid, rejected = [], Counter()
    for sid in ids:
        try:
            with args.source.open("rb") as handle:
                handle.seek(offsets[int(sid.split("|")[1])])
                record = json.loads(handle.readline())
            ms = _messages(record)
            ms = [{"role": m["role"], "content": m["content"]} for m in ms]
            if C.has_fresh_turn_boundaries(ms):
                valid.append((sid, ms))
            else:
                rejected["boundaries"] += 1
        except Exception as exc:  # noqa: BLE001
            rejected[type(exc).__name__] += 1
    rng = random.Random(int.from_bytes(C.rank(SEED, "topup-targets"), "big"))
    targets = []
    for op, n in TARGETS:
        kinds = C.kinds_for(op)
        for i in range(n):
            if op == "revoke":
                kind = "T1" if i % 2 == 0 else "T8"
            else:
                kind = kinds[i % len(kinds)]
            targets.append((kind, op, (1, 4, 8)[i % 3]))
    rng.shuffle(targets)
    sids = [sid for sid, _ in valid]
    rng.shuffle(sids)
    source_map = {sid: ms for sid, ms in valid}
    phrases = json.loads(C.PHRASES.read_bytes())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.QWEN), local_files_only=True)
    items, records, sources = [], {}, {}
    for slot, (kind, op, r_count) in enumerate(targets):
        sid = sids[slot % len(sids)]
        messages = source_map[sid]
        assignment = {
            "source_id": sid, "reset_type": kind, "operation": op,
            "r_count": r_count,
            "event_seed": int.from_bytes(C.rank(SEED, "topup", str(slot), sid), "big") % (2**63),
        }
        try:
            events = C.plan_events(assignment, phrases)
            item, recs = C.build_item(sid, messages, assignment, events,
                                      {"qwen": tok}, len(items) + 1)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"topup_construct_fail": slot, "reason": type(exc).__name__}), flush=True)
            continue
        number = len(items) + 1
        item_id = f"sealedT|{number:04d}|{sid}|R{r_count}|{op}"
        item["item_id"] = item_id
        items.append(item)
        records[item_id] = recs
        sources[sid] = messages
    C.private_write(run / "items_private.json", items)
    C.private_write(run / "records_private.json", records)
    C.private_write(run / "sources_private.json", sources)
    summary = {
        "stage": "sealed300_topup_plan", "items": len(items),
        "operations": dict(Counter(i["operation"] for i in items)),
        "revoke_T1_T8": sum(1 for i in items if i["operation"] == "revoke"
                            and i["reset_type"] in {"T1", "T8"}),
        "cells": dict(sorted(Counter(f"{i['reset_type']}:R{i['r_count']}:{i['operation']}" for i in items).items())),
    }
    C.dump(run / "plan_private.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
