#!/usr/bin/env python3
"""Freeze and prepare the non-same-value part of the authorized dev repair."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.reset_p7_eight_main import select_items
from scripts.reset_p11_a_dev import _private_create
from seahaze.reset.dev_repair_preparation import prepare_dev_repair


def main():
    parser = argparse.ArgumentParser()
    for name in ("original", "v1", "v2", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--expected-source", type=int, default=1206)
    parser.add_argument("--expected-dev", type=int, default=489)
    parser.add_argument("--expected-selected", type=int, default=395)
    parser.add_argument("--expected-keys", type=int, default=249)
    parser.add_argument("--expected-same", type=int, default=37)
    args = parser.parse_args()
    raw = [path.read_bytes() for path in (args.original, args.v1, args.v2)]
    original, v1, v2 = ([json.loads(line) for line in value.splitlines() if line.strip()] for value in raw)
    if len(original) != args.expected_source or len(v1) != args.expected_dev or len(v2) != args.expected_dev:
        raise ValueError("repair source coverage differs from expectation")
    selected = select_items(v2, args.expected_selected)
    prepared = prepare_dev_repair(original, v1, v2, selected, expected_keys=args.expected_keys,
                                  expected_same=args.expected_same)
    result = {"stage": "dev_repair_prepared", "code_commit": args.code_commit,
              "input_digests_private": [hashlib.sha256(data).hexdigest() for data in raw], **prepared}
    _private_create(args.out, result)
    print(json.dumps({"selected": len(prepared["selected_v2_ids_private"]),
                      "same_value_held": len(prepared["same_value_keys_private"]),
                      "requests": len(prepared["requests_private"]), "generated": 0}))


if __name__ == "__main__":
    main()
