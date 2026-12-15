#!/usr/bin/env python3
"""Item 6b: construct 300 items from the sealed-300 source split.

Same construction pipeline as core3 (p14b_core3.build_item / plan_events),
with quotas: revoke 180 (T1+T8 >= 100), revise 120, balanced across R=1/4/8,
one item per sealed source.  No content is printed by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from scripts.dev3v2 import p14b_core3 as C
from seahaze.reset.fresh_split import split_ids
from seahaze.reset.fresh_source import _messages

SEED = "20261215-sealed300"

# (reset_type, operation, r_count, count) -> 300 total
QUOTAS = {
    **{("T1", "revoke", r): c for r, c in zip((1, 4, 8), (17, 17, 16))},
    **{("T8", "revoke", r): c for r, c in zip((1, 4, 8), (17, 17, 16))},
    **{("T2", "revoke", r): c for r, c in zip((1, 4, 8), (7, 7, 6))},
    **{("T3", "revoke", r): c for r, c in zip((1, 4, 8), (7, 7, 6))},
    **{("T4", "revoke", r): c for r, c in zip((1, 4, 8), (7, 7, 6))},
    **{("T6", "revoke", r): c for r, c in zip((1, 4, 8), (7, 7, 6))},
    **{("T1", "revise", r): 10 for r in (1, 4, 8)},
    **{("T2", "revise", r): 10 for r in (1, 4, 8)},
    **{("T3", "revise", r): 10 for r in (1, 4, 8)},
    **{("T8", "revise", r): 10 for r in (1, 4, 8)},
}


def sealed_ids():
    eligible = json.loads((C.ROOT / "runs/p14b/core3/scale1/eligible_private.json").read_bytes())["ids"]
    splits = split_ids(eligible, seed="20261211-ruling-12-12-fresh-s1", dev3=900, demo=150)
    ready = json.loads(Path("/data/Research/p13_extract/runs/p13/fresh_ids_20261211_2255/ids/READY.json").read_bytes())
    for name in ("sealed", "dev3", "demo", "core3"):
        text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in splits[name])
        if hashlib.sha256(text.encode()).hexdigest() != ready["split_digests"][name]:
            raise RuntimeError(f"split digest mismatch: {name}")
    return splits["sealed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=C.PIPPA)
    args = ap.parse_args()
    run = args.out
    run.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (run / "items_private.json").exists():
        raise FileExistsError("sealed300 plan already exists")
    ids = sealed_ids()
    if len(ids) != 300:
        raise RuntimeError("sealed split must contain 300 IDs")
    targets = ([(k, op, r) for (k, op, r), c in QUOTAS.items() for _ in range(c)])
    if len(targets) != 300:
        raise RuntimeError("quota total must be 300")
    rng = random.Random(int.from_bytes(C.rank(SEED, "targets"), "big"))
    rng.shuffle(targets)
    sids = list(ids)
    rng.shuffle(sids)
    phrases = json.loads(C.PHRASES.read_bytes())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.QWEN), local_files_only=True)
    offsets = C.source_offsets(args.source)
    items, records, sources, failures = [], {}, {}, []
    for source_id, (kind, op, r_count) in zip(sids, targets, strict=True):
        index = int(source_id.split("|")[1])
        try:
            with args.source.open("rb") as handle:
                handle.seek(offsets[index])
                record = json.loads(handle.readline())
            messages = _messages(record)
            messages = [{"role": m["role"], "content": m["content"]} for m in messages]
            if not C.has_fresh_turn_boundaries(messages):
                failures.append({"source_id": source_id, "reason": "boundaries"})
                continue
        except Exception as exc:  # noqa: BLE001
            failures.append({"source_id": source_id, "reason": "source", "error": repr(exc)})
            continue
        assignment = {
            "source_id": source_id, "reset_type": kind, "operation": op,
            "r_count": r_count,
            "event_seed": int.from_bytes(C.rank(SEED, source_id), "big") % (2**63),
        }
        try:
            events = C.plan_events(assignment, phrases)
            item, recs = C.build_item(source_id, messages, assignment, events,
                                      {"qwen": tok}, len(items) + 1)
        except Exception as exc:  # noqa: BLE001
            failures.append({"source_id": source_id, "reason": "construction", "error": repr(exc)})
            continue
        number = len(items) + 1
        item_id = f"sealed|{number:04d}|{source_id}|R{r_count}|{op}"
        item["item_id"] = item_id
        items.append(item)
        records[item_id] = recs
        sources[source_id] = messages
    C.private_write(run / "items_private.json", items)
    C.private_write(run / "records_private.json", records)
    C.private_write(run / "sources_private.json", sources)
    summary = {
        "stage": "sealed300_plan", "items": len(items), "target": 300,
        "distinct_sources": len({i["base_id"] for i in items}),
        "failures": len(failures),
        "operations": dict(Counter(i["operation"] for i in items)),
        "revoke_T1_T8": sum(1 for i in items if i["operation"] == "revoke"
                            and i["reset_type"] in {"T1", "T8"}),
        "cells": {f"{k}:R{r}:{op}": v for (k, op, r), v in sorted(QUOTAS.items())},
    }
    C.dump(run / "plan_private.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
