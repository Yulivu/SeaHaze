#!/usr/bin/env python3
"""Allocate fresh sources and seeds for rejected pilot items, without retries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.reset_fresh_pilot_plan import write_private


def replacement_plan(original, merged, *, seed):
    rows, reserve = original["assignments"], original["reserve"]
    entries = merged["entries_private"]
    by_index = {row["pilot_index"]: row for row in rows}
    if (merged.get("stage") != "semantic_merge_only" or len(rows) != 60 or len(by_index) != 60
            or len(entries) != 60 or len({entry["assignment"]["pilot_index"] for entry in entries}) != 60
            or any(by_index.get(entry["assignment"]["pilot_index"]) != entry["assignment"] for entry in entries)):
        raise ValueError("fresh replacement source plan or merge mismatch")
    rejected = [entry for entry in entries if entry["category"] != "semantic_pass_only"]
    if not rejected or len(reserve) < len(rejected) or len(set(reserve)) != len(reserve):
        raise ValueError("fresh replacement reserve exhausted or unnecessary")
    original_sources = {row["source_id"] for row in rows}
    if original_sources & set(reserve):
        raise ValueError("fresh replacement sources overlap prior attempts")
    seeds = {row["event_seed"] for row in rows}
    replacement = []
    for entry, source in zip(rejected, reserve, strict=False):
        row = entry["assignment"]
        data = json.dumps(["fresh-replacement-v1", seed, row["pilot_index"], source]).encode()
        event_seed = int.from_bytes(hashlib.sha256(data).digest()[:8], "big")
        if event_seed in seeds:
            raise ValueError("fresh replacement event seed collision")
        seeds.add(event_seed)
        replacement.append({**row, "source_id": source, "event_seed": event_seed})
    return {"assignments": replacement, "reserve": reserve[len(replacement):]}


def create(*, plan_dir, merge_path, out, seed, code_commit):
    if not isinstance(seed, str) or not seed.strip() or len(code_commit) != 40:
        raise ValueError("fresh replacement provenance missing")
    if out.exists():
        raise FileExistsError("fresh replacement output exists")
    raw_plan = (plan_dir / "plan_private.json").read_bytes()
    raw_merge = merge_path.read_bytes()
    parent = json.loads((plan_dir / "READY_private.json").read_bytes())
    if parent.get("stage") != "fresh_pilot_plan_only":
        raise ValueError("fresh replacement parent plan invalid")
    plan = replacement_plan(json.loads(raw_plan), json.loads(raw_merge), seed=seed)
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    write_private(out / "plan_private.json", plan)
    write_private(out / "READY_private.json", {"stage": "fresh_replacement_plan_only",
        "code_commit": code_commit, "seed": seed, "primary_items": len(plan["assignments"]),
        "reserve_sources": len(plan["reserve"]), "dev3_id_digest_private": parent["dev3_id_digest_private"],
        "parent_plan_digest_private": hashlib.sha256(raw_plan).hexdigest(),
        "semantic_merge_digest_private": hashlib.sha256(raw_merge).hexdigest()})
    return {"replacement_items": len(plan["assignments"]), "reserve_sources": len(plan["reserve"])}


def main():
    parser = argparse.ArgumentParser()
    for name in ("plan-dir", "merge", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(create(plan_dir=args.plan_dir, merge_path=args.merge, out=args.out,
                            seed=args.seed, code_commit=args.code_commit)), flush=True)


if __name__ == "__main__":
    main()
