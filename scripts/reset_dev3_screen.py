#!/usr/bin/env python3
"""Create an immutable, auditable reporting mask for the final dev3 items."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from scripts.reset_fresh_generate_stage import private_write
from seahaze.reset.dev3_screen import screen_item


def build(items, *, source_digest, code_commit):
    if not items or len({item["item_id"] for item in items}) != len(items):
        raise ValueError("screen input must have distinct, nonempty item coverage")
    decisions, groups = {}, {}
    for item in items:
        operation, kind, r = item["operation"], item["reset_type"], item["r_count"]
        if operation not in {"revoke", "revise", "mention", "keep", "control"} or r not in {1, 4, 8}:
            raise ValueError("unexpected dev3 operation or R")
        decision = screen_item(item)
        decisions[item["item_id"]] = {"operation": operation, "reset_type": kind, "r_count": r,
                                       "setting_id": item["setting"]["setting_id"], **decision}
        for label in ("all", f"operation:{operation}", f"{operation}:{kind}", f"{operation}:R={r}",
                      f"{operation}:{kind}:R={r}"):
            counter = groups.setdefault(label, Counter())
            counter["before"] += 1
            counter["excluded"] += decision["exclude"]
            counter["retained"] += not decision["exclude"]
        for reason in decision["reasons"]:
            groups.setdefault(f"reason:{reason}", Counter())["items"] += 1
    if any(row["exclude"] and row["operation"] not in {"revoke", "mention"} for row in decisions.values()):
        raise ValueError("screen excluded an unauthorized operation")
    summary = {"source_sha256_private": source_digest, "screen_code_commit": code_commit,
               "items": len(items), "excluded": sum(row["exclude"] for row in decisions.values()),
               "retained": sum(not row["exclude"] for row in decisions.values()),
               "groups": {key: dict(counter) for key, counter in sorted(groups.items())},
               "interpretation": "focus-item lexical screen; not a new generation or a semantic judge"}
    return {"summary": summary, "decisions_private": decisions}


def run(items_path, out, commit):
    raw = items_path.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    result = build(items, source_digest=hashlib.sha256(raw).hexdigest(), code_commit=commit)
    os.umask(0o077)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_write(out / "screen_private.json", result)
    private_write(out / "summary_private.json", result["summary"])
    print(json.dumps(result["summary"], ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    run(args.items, args.out, args.code_commit)


if __name__ == "__main__":
    main()
