#!/usr/bin/env python3
"""Plan balanced dev3 candidates from the already validated fresh source pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from scripts.reset_fresh_pilot_plan import write_private
from seahaze.reset.design import P7_ALLOWED_OPERATIONS


def plan(pool, *, count, seed, forbidden_seeds):
    if (len(pool) < 60 or len(set(pool)) != len(pool) or count < 60
            or not isinstance(seed, str) or not seed.strip()):
        raise ValueError("fresh full plan pool or configuration invalid")
    rng = random.Random(int.from_bytes(hashlib.sha256(seed.encode()).digest(), "big"))
    cells = sorted((kind, op) for kind, ops in P7_ALLOWED_OPERATIONS.items() for op in ops)
    schedule = (cells * (count // len(cells))) + rng.sample(cells, count % len(cells))
    rng.shuffle(schedule)
    r_values = ([1] * (count * 60 // 100) + [4] * (count * 25 // 100))
    r_values += [8] * (count - len(r_values))
    rng.shuffle(r_values)
    sources = []
    while len(sources) < count:
        cycle = list(pool)
        rng.shuffle(cycle)
        sources.extend(cycle)
    seen, rows = set(forbidden_seeds), []
    for index, (source, (kind, op), r_count) in enumerate(zip(sources, schedule, r_values, strict=False), 60):
        event_seed = int.from_bytes(hashlib.sha256(
            json.dumps(["fresh-full-v1", seed, index, source], ensure_ascii=False).encode()).digest()[:8], "big")
        if event_seed in seen:
            raise ValueError("fresh full plan event seed collision")
        seen.add(event_seed)
        rows.append({"source_id": source, "reset_type": kind, "operation": op,
                     "r_count": r_count, "event_seed": event_seed, "pilot_index": index})
    return rows


def create(*, parent, prior_plans, out, seed, commit, count=500):
    if out.exists() or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("fresh full plan output or commit invalid")
    ready = json.loads((parent / "READY_private.json").read_bytes())
    old = json.loads((parent / "plan_private.json").read_bytes())
    if ready.get("stage") != "fresh_pilot_plan_only":
        raise ValueError("fresh full parent plan invalid")
    pool = [row["source_id"] for row in old["assignments"]] + old["reserve"]
    if len(pool) != ready.get("alternating_both_roles"):
        raise ValueError("fresh full eligible pool count mismatch")
    forbidden = {row["event_seed"] for row in old["assignments"]}
    for path in prior_plans:
        previous = json.loads((path / "plan_private.json").read_bytes())
        forbidden.update(row["event_seed"] for row in previous["assignments"])
    rows = plan(pool, count=count, seed=seed, forbidden_seeds=forbidden)
    cells = Counter((row["reset_type"], row["operation"]) for row in rows)
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    write_private(out / "plan_private.json", {"assignments": rows, "reserve": []})
    manifest = {"stage": "fresh_full_plan_only", "code_commit": commit, "seed": seed,
                "primary_items": len(rows), "eligible_sources": len(pool),
                "distinct_sources": len({row["source_id"] for row in rows}),
                "dev3_id_digest_private": ready["dev3_id_digest_private"],
                "parent_digest_private": hashlib.sha256((parent / "plan_private.json").read_bytes()).hexdigest(),
                "source_reuse": len(rows) > len(pool), "cell_targets": {f"{k}:{op}": n for (k, op), n in cells.items()}}
    write_private(out / "READY_private.json", manifest)
    return {key: manifest[key] for key in ("primary_items", "eligible_sources", "distinct_sources", "source_reuse")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--prior-plan", action="append", type=Path, default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(create(parent=args.parent, prior_plans=args.prior_plan, out=args.out,
                            seed=args.seed, commit=args.commit, count=args.count)), flush=True)


if __name__ == "__main__":
    main()
