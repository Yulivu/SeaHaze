#!/usr/bin/env python3
"""Select the deterministic S6a 60-item probe."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from seahaze.reset.sampling import select_balanced_by_operation


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args) -> int:
    items = select_balanced_by_operation(
        _read_jsonl(args.items),
        quotas={"keep": 10, "mention": 10, "revoke": 20, "revise": 20},
        seed=args.seed,
    )
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "s6a_items_private.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "by_operation": dict(Counter(item["operation"] for item in items)),
        "by_type": dict(Counter(item["reset_type"] for item in items)),
        "by_ambiguity": dict(Counter(item["ambiguity"] for item in items)),
    }
    (args.out / "s6a_selection_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261207)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
