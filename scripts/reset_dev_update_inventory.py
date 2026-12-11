#!/usr/bin/env python3
"""Count saved dev update candidates without reconstructing or selecting them."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.reset_p11_a_dev import _private_create
from seahaze.reset.dev_update_inventory import inventory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    raw = [path.read_bytes() for path in (args.dev, *args.source)]
    rows = [[json.loads(line) for line in data.splitlines() if line.strip()] for data in raw]
    summary = inventory(rows[0], rows[1:])
    _private_create(args.out, {"stage": "dev_update_candidate_inventory", "code_commit": args.code_commit,
                               "input_digests_private": [hashlib.sha256(data).hexdigest() for data in raw],
                               "source_lineage_verified": False, "reconstructed": False, **summary})
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
