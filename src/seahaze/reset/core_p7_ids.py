"""Verify P4's source/reserve split using identifier-only manifests.

Manifests contain one JSON string per line, never dialogue records. The P4 F2
builder sorted the input IDs, shuffled them using the recorded seed, and took
the first 300 as reserve. An independent reserve-ID list must match exactly.
"""

from __future__ import annotations

import json
import random
from pathlib import Path


def read_id_manifest(path: Path) -> list[str]:
    ids = []
    with path.open("rb") as handle:
        while True:
            first = handle.read(1)
            if not first:
                break
            if first != b'"':
                raise ValueError("identifier manifest must contain JSON strings only")
            raw = first + handle.readline(256)
            if len(raw) > 256 or not raw.endswith(b"\n"):
                raise ValueError("identifier manifest must contain short, newline-terminated records")
            try:
                value = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                raise ValueError("invalid identifier manifest") from None
            if not isinstance(value, str) or not value or len(value) > 128:
                raise ValueError("invalid identifier")
            ids.append(value)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("identifier manifest is empty or contains duplicates")
    return ids


def verify_f2_split(sealed_ids, reserved_ids, dev_ids, *, seed, expected_sealed=1349, reserve_count=300):
    if (len(sealed_ids) != expected_sealed or len(set(sealed_ids)) != expected_sealed
            or len(reserved_ids) != reserve_count or len(set(reserved_ids)) != reserve_count
            or not dev_ids or len(set(dev_ids)) != len(dev_ids)):
        raise ValueError("missing, duplicate or unexpected source identifiers")
    ordered = sorted(sealed_ids)
    random.Random(seed).shuffle(ordered)
    reserved = set(ordered[:reserve_count])
    active = set(ordered[reserve_count:])
    if reserved != set(reserved_ids):
        raise ValueError("independent reserve IDs disagree with the recorded P4 F2 selection")
    if set(dev_ids) & (active | reserved):
        raise ValueError("P4 dev and F2 source IDs overlap")
    return active, reserved
