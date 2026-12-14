"""CPU-only dev3 unchanged-rule copies; never generates model responses."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from seahaze.reset.noninterference import duplicate_item

CONDITIONS = ("none", "v4-given", "CICM-extended-given")


def prepare(data):
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError("input items missing")
    if len({item["item_id"] for item in items}) != len(items):
        raise ValueError("duplicate source item ID")
    chosen = [item for item in items if item.get("operation") in {"revoke", "revise"}
              and item.get("r_count") in {4, 8}]
    if not chosen:
        raise ValueError("no eligible R=4/8 changed items")
    copies = [duplicate_item(item) for item in chosen]
    if len({item["item_id"] for item in copies}) != len(chosen):
        raise ValueError("duplicate noninterference item ID")
    counts = Counter(f'{item["r_count"]}:{item["operation"]}' for item in copies)
    return {"stage": "noninterference_items_only_no_model", "conditions": list(CONDITIONS),
            "source_items": len(items), "eligible_items": len(chosen), "counts": dict(sorted(counts.items())),
            "items": copies}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.items.read_bytes()
    result = prepare(json.loads(raw))
    result["source_sha256"] = hashlib.sha256(raw).hexdigest()
    encoded = (json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({key: result[key] for key in ("stage", "source_items", "eligible_items", "counts")}))


if __name__ == "__main__":
    main()
