#!/usr/bin/env python3
"""Merge disjoint phase behavior row checkpoints into one root.

Task 3 runs behavior on the content release and the other release on separate
GPUs for throughput; the two releases partition the expanded benchmark.  This
utility merges ``<root>/<family>/rows_<condition>.json`` dictionaries, failing
on duplicate item ids with conflicting rows.  Private rows stay on the remote
host and are never printed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def load(path):
    path = Path(path)
    return json.loads(path.read_bytes()) if path.exists() else {}


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=Path, required=True)
    ap.add_argument("--source", type=Path, action="append", required=True)
    ap.add_argument("--exclude", action="append", default=[])
    args = ap.parse_args()
    sources = [Path(s) for s in args.source]
    excluded = set(args.exclude)
    summary = {"stage": "expand_merge", "target": str(args.target),
               "sources": [str(s) for s in sources], "files": {}, "duplicates": 0}
    for src in sources:
        if not src.exists():
            raise FileNotFoundError(src)
        for fam_dir in sorted(p for p in src.iterdir() if p.is_dir()):
            if fam_dir.name in excluded:
                continue
            for rows_path in sorted(fam_dir.glob("rows_*.json")):
                target_path = args.target / fam_dir.name / rows_path.name
                merged = load(target_path)
                incoming = load(rows_path)
                if not isinstance(merged, dict) or not isinstance(incoming, dict):
                    raise ValueError(f"bad rows file: {rows_path}")
                for key, row in incoming.items():
                    if key in merged and merged[key] != row:
                        raise RuntimeError(f"conflicting row for {key} in {rows_path}")
                    if key in merged:
                        summary["duplicates"] += 1
                    merged[key] = row
                dump(target_path, merged)
                summary["files"][f"{fam_dir.name}/{rows_path.name}"] = len(merged)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
