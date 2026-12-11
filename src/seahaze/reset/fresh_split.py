"""Deterministic, disjoint identifier-only splits for a fresh ReSet pool.

This module does not read dialogues, discover source IDs, or certify the
eligibility or provenance of an input pool. Those are separate gates.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

SPLITS = ("sealed", "dev3", "demo", "core3")


def split_ids(ids, *, seed: str, dev3: int, demo: int):
    if not isinstance(seed, str) or not seed.strip():
        raise ValueError("a recorded nonempty seed is required")
    if any(type(value) is not int or value < 1 for value in (dev3, demo)):
        raise ValueError("dev3 and demo ID allocations must be positive")
    values = list(ids)
    if any(not isinstance(value, str) or not value or "\n" in value for value in values):
        raise ValueError("source IDs must be nonempty single-line strings")
    if len(values) != len(set(values)):
        raise ValueError("duplicate source ID")
    if len(values) <= 300 + dev3 + demo:
        raise ValueError("not enough source IDs for four nonempty splits")

    def rank(value):
        # JSON encoding makes seed/ID boundaries unambiguous across platforms.
        raw = json.dumps(["ReSet-fresh-id-v1", seed, value], ensure_ascii=False).encode()
        return hashlib.sha256(raw).digest(), value

    ordered = sorted(values, key=rank)
    ends = (300, 300 + dev3, 300 + dev3 + demo, len(ordered))
    starts = (0, *ends[:-1])
    return {name: ordered[start:end] for name, start, end in zip(SPLITS, starts, ends, strict=True)}


def write_id_splits(directory: Path, splits: dict, *, seed: str, provenance: dict | None = None):
    """Write into a new private directory; never reuse or overwrite outputs.

    The final READY file is written only after all four complete manifests.
    Failed partial directories are intentionally preserved for inspection.
    """
    if set(splits) != set(SPLITS) or not isinstance(seed, str) or not seed.strip():
        raise ValueError("invalid split or seed")
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("invalid source provenance")
    all_ids = []
    for name in SPLITS:
        values = splits[name]
        if not isinstance(values, list) or not values:
            raise ValueError("all splits must be nonempty lists")
        if any(not isinstance(value, str) or not value or "\n" in value for value in values):
            raise ValueError("invalid identifier")
        all_ids.extend(values)
    if len(splits["sealed"]) != 300 or len(set(all_ids)) != len(all_ids):
        raise ValueError("invalid sealed count or overlapping IDs")
    if split_ids(all_ids, seed=seed, dev3=len(splits["dev3"]), demo=len(splits["demo"])) != splits:
        raise ValueError("splits do not match the recorded seed")
    directory.mkdir(mode=0o700, parents=False, exist_ok=False)

    def create(name, text):
        fd = os.open(directory / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())

    digests = {}
    for name in SPLITS:
        text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in splits[name])
        digests[name] = hashlib.sha256(text.encode()).hexdigest()
        create(f"{name}.jsonl", text)
    pool_text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sorted(all_ids))
    ready = {"seed": seed, "counts": {k: len(splits[k]) for k in SPLITS},
             "split_digests": digests, "pool_digest": hashlib.sha256(pool_text.encode()).hexdigest(),
             "provenance": provenance}
    create("READY.json", json.dumps(ready) + "\n")
