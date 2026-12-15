#!/usr/bin/env python3
"""Item 7 fill: reuse the 34 valid >8K unused long sources to build enough candidates.

Only 34 unused PIPPA sources passed boundary+length>8192 scans; to allow the
generation/judge pipeline to yield at least 33 revoke + 28 revise >8K items,
construct 52 revoke + 44 revise candidates from those 34 long sealed-free
sources with distinct event seeds.  Contents are never printed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts.dev3v2 import p14b_core3 as C

SEED = "20261215-longfill"
TARGETS = {"revoke": 52, "revise": 44}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    source_map = json.loads(args.sources.read_bytes())
    sids = sorted(source_map)
    if not sids:
        raise RuntimeError("no long sources")
    run = args.out
    run.mkdir(parents=True, exist_ok=True, mode=0o700)
    if (run / "items_private.json").exists():
        raise FileExistsError("item7 fill already exists")
    targets = [op for op, n in TARGETS.items() for _ in range(n)]
    rng = random.Random(int.from_bytes(C.rank(SEED, "targets"), "big"))
    rng.shuffle(targets)
    sid_order = list(sids)
    rng.shuffle(sid_order)
    kinds = {"revoke": C.kinds_for("revoke"), "revise": C.kinds_for("revise")}
    phrases = json.loads(C.PHRASES.read_bytes())
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.QWEN), local_files_only=True)
    items, records, sources = [], {}, {}
    failures = Counter()
    for slot, op in enumerate(targets):
        sid = sid_order[slot % len(sid_order)]
        ms = source_map[sid]
        kind = kinds[op][slot % len(kinds[op])]
        r_count = (1, 4, 8)[(slot // len(sid_order)) % 3]
        assignment = {"source_id": sid, "reset_type": kind, "operation": op,
                      "r_count": r_count,
                      "event_seed": int.from_bytes(C.rank(SEED, str(slot), sid), "big") % (2**63)}
        try:
            if not C.has_fresh_turn_boundaries(ms):
                failures["boundaries"] += 1
                continue
            events = C.plan_events(assignment, phrases)
            item, recs = C.build_item(sid, ms, assignment, events, {"qwen": tok}, len(items) + 1)
            idx = item["positions"]["probe_message_index"]
            ids = tok.apply_chat_template(item["messages"][:idx + 1], tokenize=True,
                                          add_generation_prompt=True, enable_thinking=False, return_dict=False)
            length = len(ids)
        except Exception as exc:  # noqa: BLE001
            failures[type(exc).__name__] += 1
            continue
        if length <= 8000:
            failures["short"] += 1
            continue
        item["item_id"] = f"coreLF|{len(items)+1:04d}|{sid}|R{r_count}|{op}"
        item["token_len_qwen"] = length
        items.append(item)
        records[item["item_id"]] = recs
        sources[sid] = ms
    C.private_write(run / "items_private.json", items)
    C.private_write(run / "records_private.json", records)
    C.private_write(run / "sources_private.json", sources)
    bins = Counter()
    for i in items:
        n = i["token_len_qwen"]
        bins["8-16K" if n < 16000 else ">=16K"] += 1
    summary = {"stage": "item7_long_fill", "items": len(items),
               "operations": dict(Counter(i["operation"] for i in items)),
               "bins": dict(bins), "distinct_sources": len(sources),
               "uses_histogram": dict(sorted(Counter(Counter(i["base_id"] for i in items).values()).items())),
               "failures": dict(failures),
               "min_len": min((i["token_len_qwen"] for i in items), default=None),
               "max_len": max((i["token_len_qwen"] for i in items), default=None)}
    C.dump(run / "plan_private.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
