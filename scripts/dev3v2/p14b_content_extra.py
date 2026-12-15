#!/usr/bin/env python3
"""Follow-up: extra core3 content-class (T1/T8) revoke items up to 150 total.

Constructs 120 candidate items (60 T1 / 60 T8 revoke, balanced R1/R4/R8) from
PIPPA sources not used by dev3, the demo pilot, or core3 scale1 (and not
source index 479).  After the normal Qwen/Gemma generation/settle pipeline,
selects exactly 83 accepted items: T1 42 (14 per R), T8 41 (14,14,13 per R).
Together with the existing core3 T1/T8 revoke items (33+34=67) this gives
150 items (75 T1, 75 T8).  Existing releases and results are not modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from scripts.dev3v2 import p14b_core3 as C

SEED = "20261215-content-extra"
PLAN_QUOTAS = {("T1", 1): 20, ("T1", 4): 20, ("T1", 8): 20,
               ("T8", 1): 20, ("T8", 4): 20, ("T8", 8): 20}
SELECT_QUOTAS = {("T1", 1): 14, ("T1", 4): 14, ("T1", 8): 14,
                 ("T8", 1): 14, ("T8", 4): 14, ("T8", 8): 13}


def used_sources() -> set[str]:
    used: set[str] = set()
    dev = json.loads((C.ROOT / C.RELEASE).read_bytes())
    used.update(item["base_id"] for item in dev["items"])
    demo_path = C.DEMO
    if demo_path.exists():
        raw = json.loads(demo_path.read_bytes())
        rows = raw.get("assignments", raw if isinstance(raw, list) else [])
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("source_id"), str):
                used.add(row["source_id"])
    for rel in ("runs/p14b/core3/scale1/release_private.json",
                "runs/p14b/core3/scale1/items_private.json"):
        path = C.ROOT / rel
        if exists(path):
            data = json.loads(path.read_bytes())
            items = data["items"] if isinstance(data, dict) else data
            used.update(item["base_id"] for item in items
                        if isinstance(item, dict) and "base_id" in item)
    # item 479 exclusion and its source index
    used.add("pippa|000479")
    return used


def exists(path: Path) -> bool:
    return path.exists()


def load_eligible(run: Path, source: Path):
    cache = C.ROOT / "runs/p14b/core3/scale1/eligible_private.json"
    if cache.exists():
        data = json.loads(cache.read_bytes())
        if data.get("source_sha256") == hashlib.sha256(source.read_bytes()).hexdigest():
            C.private_write(run / "eligible_private.json", data)
            return data["ids"]
    return C.scan_ids(run, source)


def plan(args):
    run = Path(args.out)
    run.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (run / "items_private.json").exists():
        raise FileExistsError("content-extra plan already exists")
    source = Path(args.source)
    ids = load_eligible(run, source)
    used = used_sources()
    pool = [value for value in ids if value not in used]
    if len(pool) < 120:
        raise RuntimeError(f"only {len(pool)} unused eligible sources")
    rng = random.Random(int.from_bytes(C.rank(SEED, "order"), "big"))
    rng.shuffle(pool)

    targets = [(kind, r) for (kind, r), count in PATTERN for _ in range(count)]
    trng = random.Random(int.from_bytes(C.rank(SEED, "targets"), "big"))
    trng.shuffle(targets)
    phrases = json.loads(C.PHRASES.read_bytes())
    from transformers import AutoTokenizer

    tokenizers = {"qwen": AutoTokenizer.from_pretrained(str(C.QWEN), local_files_only=True)}
    from seahaze.reset.fresh_source import _messages

    offsets = C.source_offsets(source)
    cursor = 0
    items, records, sources, failures = [], {}, {}, []
    while len(items) < len(targets) and cursor < len(pool):
        source_id = pool[cursor]
        cursor += 1
        index = int(source_id.split("|")[1])
        try:
            with source.open("rb") as handle:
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
        kind, r_count = targets[len(items)]
        assignment = {
            "source_id": source_id, "reset_type": kind, "operation": "revoke",
            "r_count": r_count,
            "event_seed": int.from_bytes(C.rank(SEED, source_id), "big") % (2**63),
        }
        try:
            events = C.plan_events(assignment, phrases)
            item, recs = C.build_item(source_id, messages, assignment, events,
                                      tokenizers, len(items) + 1)
        except Exception as exc:  # noqa: BLE001
            failures.append({"source_id": source_id, "reason": "construction",
                             "error": repr(exc)})
            continue
        number = len(items) + 1
        new_id = f"corex|{number:04d}|{source_id}|R{r_count}|revoke"
        item["item_id"] = new_id
        items.append(item)
        records[new_id] = recs
        sources[source_id] = messages
    if len(items) != len(targets):
        raise RuntimeError(f"only constructed {len(items)}/{len(targets)}: {failures[:5]}")
    C.private_write(run / "items_private.json", items)
    C.private_write(run / "records_private.json", records)
    C.private_write(run / "sources_private.json", sources)
    summary = {
        "stage": "content_extra_plan", "items": len(items),
        "distinct_sources": len({i["base_id"] for i in items}),
        "used_before": len(used), "eligible": len(ids), "pool": len(pool),
        "seed": SEED, "failures": failures,
        "cells": {f"{kind}:R{r}": sum(1 for i in items
                                      if i["reset_type"] == kind and i["r_count"] == r)
                  for kind, r in sorted(PLAN_QUOTAS)},
    }
    C.dump(run / "plan_private.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


PATTERN = sorted(PLAN_QUOTAS.items())


def curate(args):
    run = Path(args.run)
    release_path = run / "release_private.json"
    release = json.loads(release_path.read_bytes())
    items = release["items"]
    used_ids: set[str] = set()
    selected = []
    pools: dict[tuple[str, int], list[dict]] = {}
    for item in items:
        pools.setdefault((item["reset_type"], item["r_count"]), []).append(item)
    for key in pools:
        pools[key].sort(key=lambda item: item["item_id"])
    for key, quota in sorted(SELECT_QUOTAS.items()):
        for item in pools.get(key, [])[:quota]:
            selected.append(item)
            used_ids.add(item["item_id"])
    for kind, target in (("T1", 42), ("T8", 41)):
        have = sum(1 for item in selected if item["reset_type"] == kind)
        need = target - have
        if need > 0:
            rest = sorted((item for item in items if item["reset_type"] == kind
                           and item["item_id"] not in used_ids),
                          key=lambda item: item["item_id"])
            if len(rest) < need:
                raise RuntimeError(f"not enough accepted {kind} items: have {have}, "
                                   f"rest {len(rest)}, need {need}")
            selected.extend(rest[:need])
            used_ids.update(item["item_id"] for item in rest[:need])
    if len(selected) != 83:
        raise RuntimeError(f"selected {len(selected)} != 83")
    counts = {}
    for item in selected:
        key = f'{item["reset_type"]}:R{item["r_count"]}:{item["operation"]}'
        counts[key] = counts.get(key, 0) + 1
    backup = run / "release_private_settled.json"
    if not backup.exists():
        C.private_write(backup, release)
    selected.sort(key=lambda item: item["item_id"])
    selected_ids = {item["item_id"] for item in selected}
    curated = dict(release)
    curated["version"] = "core3-content-extra-v1"
    curated["items"] = selected
    curated["mapping"] = [row for row in release.get("mapping", [])
                          if row.get("item_id") in selected_ids]
    C.dump(release_path, curated)
    summary = {
        "stage": "content_extra_curate", "accepted_pool": len(items),
        "selected": len(selected), "counts": counts,
        "distinct_sources": len({i["base_id"] for i in selected}),
        "ids": [item["item_id"] for item in selected],
    }
    C.dump(run / "selection_private.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "ids"}), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, default=C.PIPPA)
    c = sub.add_parser("curate")
    c.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "plan":
        plan(args)
    else:
        curate(args)


if __name__ == "__main__":
    main()
