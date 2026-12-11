#!/usr/bin/env python3
"""Check focused update prompts from one explicit dev construction record."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.reset_p11_a_dev import _private_create
from seahaze.reset.update_representatives import focus_representatives


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    raw = args.items.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    representatives = focus_representatives(items)
    summary = {"stage": "focused_update_preflight", "code_commit": args.code_commit,
               "items_digest_private": hashlib.sha256(raw).hexdigest(), "items": len(items),
               "placeholder_keys": len(representatives), "generated": 0}
    _private_create(args.out, summary)
    print(json.dumps({"items": len(items), "placeholder_keys": len(representatives), "generated": 0}))


if __name__ == "__main__":
    main()
