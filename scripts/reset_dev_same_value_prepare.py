#!/usr/bin/env python3
"""Prepare distinct-value requests for held dev events without rewriting data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.reset_dev_repair_generate import replay_preparation
from scripts.reset_p11_a_dev import _private_create
from seahaze.reset.dev_same_value_repair import prepare_same_value_requests


def prepare(prepared, original, v1, v2, phrase_table, phrase_manifest, *, code_commit):
    replay_preparation(prepared, original, v1, v2)
    held = json.loads(prepared.read_text(encoding="utf-8"))
    phrase_raw = phrase_table.read_bytes()
    manifest = json.loads(phrase_manifest.read_text(encoding="utf-8"))
    digests = manifest.get("input_digests_private")
    if (manifest.get("stage") != "t3_replacement_prepared" or not isinstance(digests, list) or len(digests) != 3
            or digests[:2] != [hashlib.sha256(path.read_bytes()).hexdigest() for path in (v1, v2)]
            or digests[2] != hashlib.sha256(phrase_raw).hexdigest()):
        raise ValueError("same-value phrase source provenance mismatch")
    source = [json.loads(line) for line in original.read_bytes().splitlines() if line.strip()]
    result = prepare_same_value_requests(held, source, json.loads(phrase_raw), expected=37)
    return {"stage": "dev_same_value_repair_prepared", "code_commit": code_commit,
            "prepared_digest_private": hashlib.sha256(prepared.read_bytes()).hexdigest(),
            "phrase_digest_private": hashlib.sha256(phrase_raw).hexdigest(),
            "phrase_manifest_digest_private": hashlib.sha256(phrase_manifest.read_bytes()).hexdigest(), **result}


def main():
    parser = argparse.ArgumentParser()
    for name in ("prepared", "original", "v1", "v2", "phrase-table", "phrase-manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    result = prepare(args.prepared, args.original, args.v1, args.v2, args.phrase_table, args.phrase_manifest,
                     code_commit=args.code_commit)
    _private_create(args.out, result)
    print(json.dumps({"requests": len(result["requests_private"]), "generated": 0, "reconstructed": 0}))


if __name__ == "__main__":
    main()
