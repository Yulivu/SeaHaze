#!/usr/bin/env python3
"""Prepare separate small demo/core3 plans; no item generation or GPU work."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from scripts.reset_core3_source_preflight import check_ids
from scripts.reset_fresh_pilot_plan import write_private
from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from seahaze.reset.fresh_assembly import has_fresh_turn_boundaries
from seahaze.reset.fresh_source import load_fresh_core3_demo_sources


def make_plan(eligible, *, split, seed):
    """Allocate 60 pilot histories, each source used at most twice here.

    A separate final core allocation must count these histories against the
    project-wide maximum of five per source. The pilot does not reserve further
    histories or imply that a core quota is attainable.
    """
    if (split not in {"demo", "core3"} or not isinstance(seed, str) or not seed.strip()
            or len(eligible) < 30 or len(eligible) != len(set(eligible))
            or any(not isinstance(value, str) or not value for value in eligible)):
        raise ValueError("pilot pool or seed invalid")
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{split}\0{seed}".encode()).digest(), "big"))
    cells = sorted((kind, op) for kind, operations in P7_ALLOWED_OPERATIONS.items() for op in operations)
    if len(cells) != 27:
        raise ValueError("unexpected design matrix")
    schedule = cells * 2 + rng.sample(cells, 6)
    r_values = [1] * 36 + [4] * 15 + [8] * 9
    rng.shuffle(schedule)
    rng.shuffle(r_values)
    sources = []
    while len(sources) < 60:
        cycle = sorted(eligible)
        rng.shuffle(cycle)
        sources.extend(cycle[:60 - len(sources)])
    rows = []
    for index, (source, (kind, op), r_count) in enumerate(zip(sources, schedule, r_values, strict=True)):
        data = json.dumps(["core3-demo-pilot-v1", split, seed, index, source], ensure_ascii=False).encode()
        event_seed = int.from_bytes(hashlib.sha256(data).digest()[:8], "big")
        rows.append({"source_id": source, "reset_type": kind, "operation": op,
                     "r_count": r_count, "event_seed": event_seed, "pilot_index": index})
    if (len({row["event_seed"] for row in rows}) != 60 or max(Counter(sources).values()) > 2
            or min(Counter((row["reset_type"], row["operation"]) for row in rows).values()) < 2):
        raise ValueError("pilot allocation invariants failed")
    return rows


def create(*, source, ids, out, split, seed, commit):
    if split not in {"demo", "core3"} or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("invalid split or commit")
    if out.exists():
        raise FileExistsError("pilot plan output exists")
    splits = check_ids(ids)
    id_path = ids / f"{split}.jsonl"
    raw = id_path.read_bytes()
    sources, rejected = load_fresh_core3_demo_sources(source_path=source, id_path=id_path,
                                                      selected_ids=splits[split])
    if id_path.read_bytes() != raw:
        raise ValueError("ID file changed during planning")
    eligible = [key for key, value in sources.items() if has_fresh_turn_boundaries(value)]
    rows = make_plan(eligible, split=split, seed=seed)
    counts = Counter(row["source_id"] for row in rows)
    summary = {"stage": "pilot_plan_only", "split": split, "code_commit": commit,
               "seed": seed, "split_sha256": hashlib.sha256(raw).hexdigest(),
               "eligible_sources": len(eligible), "source_rejected": len(rejected),
               "planned_histories": len(rows), "distinct_sources": len(counts),
               "max_planned_histories_per_source": max(counts.values()),
               "warnings": ["Not generated, judged, rendered, or accepted; no GPU work queued.",
                            "Final core quotas and the per-source limit remain separate gates.",
                            "Mention cues and independent no-replacement votes remain required."]}
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    write_private(out / "plan_private.json", {"assignments": rows})
    write_private(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "ids", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--split", choices=("demo", "core3"), required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    print(json.dumps(create(source=args.source, ids=args.ids, out=args.out, split=args.split,
                            seed=args.seed, commit=args.commit), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
