#!/usr/bin/env python3
"""Create a private 60-item fresh pilot allocation; do not assemble histories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from seahaze.reset.fresh_pilot import plan_pilot
from seahaze.reset.fresh_source import load_fresh_dev3_sources


def write_private(path, value):
    data = (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def create_plan(*, source_path, id_path, out, seed, code_commit):
    out = Path(out)
    if out.exists():
        raise FileExistsError("fresh pilot plan output already exists")
    if not isinstance(code_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", code_commit):
        raise ValueError("fresh pilot plan requires a full code commit")
    id_path = Path(id_path)
    raw = id_path.read_bytes()
    ids = [json.loads(line) for line in raw.splitlines()]
    sources, rejected = load_fresh_dev3_sources(source_path=source_path, id_path=id_path, selected_ids=ids)
    if id_path.read_bytes() != raw:
        raise ValueError("fresh dev3 ID file changed during planning")
    eligible = [source_id for source_id, messages in sources.items()
                if messages[1]["role"] == "user" and messages[-1]["role"] == "assistant"
                and all(messages[i]["role"] != messages[i + 1]["role"] for i in range(1, len(messages) - 1))]
    assignments, reserve = plan_pilot(eligible, seed=seed)
    manifest = {"stage": "fresh_pilot_plan_only", "code_commit": code_commit, "seed": seed,
                "dev3_id_digest_private": hashlib.sha256(raw).hexdigest(), "dev3_ids": len(ids),
                "source_rejected": len(rejected), "source_usable": len(sources),
                "alternating_complete_turns": len(eligible), "primary_items": len(assignments),
                "reserve_sources": len(reserve)}
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    write_private(out / "plan_private.json", {"assignments": assignments, "reserve": reserve})
    write_private(out / "READY_private.json", manifest)
    return {key: manifest[key] for key in ("dev3_ids", "source_rejected", "source_usable",
                                          "alternating_complete_turns", "primary_items", "reserve_sources")}


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "ids", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(create_plan(source_path=args.source, id_path=args.ids, out=args.out, seed=args.seed,
                                 code_commit=args.code_commit)), flush=True)


if __name__ == "__main__":
    main()
