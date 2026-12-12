#!/usr/bin/env python3
"""Count source readiness for demo/core3 without reading sealed IDs or text."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.reset_active_rejudge import private_create
from seahaze.reset.fresh_assembly import has_fresh_turn_boundaries
from seahaze.reset.fresh_source import load_fresh_core3_demo_sources


def check_ids(directory):
    ready = json.loads((directory / "READY.json").read_bytes())
    result = {}
    # Deliberately do not open sealed.jsonl; its earlier independent audit is separate.
    for split in ("dev3", "demo", "core3"):
        raw = (directory / f"{split}.jsonl").read_bytes()
        ids = [json.loads(line) for line in raw.splitlines()]
        if (len(ids) != ready["counts"][split] or len(set(ids)) != len(ids)
                or hashlib.sha256(raw).hexdigest() != ready["split_digests"][split]):
            raise ValueError("split manifest mismatch")
        result[split] = ids
    if any(set(result[first]) & set(result[second]) for first, second in
           (("dev3", "demo"), ("dev3", "core3"), ("demo", "core3"))):
        raise ValueError("nonsealed split overlap")
    return result


def inspect(source, directory):
    splits = check_ids(directory)
    result = {}
    for name in ("demo", "core3"):
        ids = splits[name]
        sources, rejected = load_fresh_core3_demo_sources(source_path=source, id_path=directory / f"{name}.jsonl",
                                                          selected_ids=ids)
        result[name] = {"ids": len(ids), "source_usable": len(sources), "source_rejected": len(rejected),
                        "alternating_both_roles": sum(has_fresh_turn_boundaries(value) for value in sources.values())}
    return {"stage": "source_preflight_only", "splits": result, "nonsealed_id_overlap": 0,
            "sealed_id_check": "not reread; relies on earlier independent split audit",
            "limitations": ["No generated items, templates, semantic judgments or five hard checks were run.",
                            "The source file was hashed in full; only selected nonsealed records were parsed."]}


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "ids", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    result = inspect(args.source, args.ids)
    result["code_commit"] = args.commit
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(args.out / "summary.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
