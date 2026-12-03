#!/usr/bin/env python3
"""CPU-only aggregation for the Supplement 30 CICM development grid."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from scripts import s20_common as s20
from scripts import s29_local_runs, s29_methods


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _rows(path: Path):
    return [
        json.loads(row.read_text(encoding="utf-8"))
        for row in sorted(path.glob("*.json"))
    ]


def _parse_original(name):
    head_text, multiplier_text = name.rsplit("-", 2)[1:]
    if not name.startswith("cicm-k"):
        raise ValueError(f"invalid original CICM condition: {name}")
    return int(head_text[1:]), int(multiplier_text[1:])


def run(args) -> int:
    none_rows = _rows(args.none_rows)
    items = [
        {
            "item_id": row["item_id"],
            "group": row["group"],
            "base_id": row["base_id"],
        }
        for row in none_rows
    ]
    old = json.loads(args.s29_metrics.read_text(encoding="utf-8"))
    original_rows = _rows(args.original_rows)
    extended_rows = _rows(args.extended_rows)
    original = {
        name: copy.deepcopy(counts)
        for name, counts in old["selection"]["settings"].items()
    }
    original_conditions = {
        row["condition"] for row in original_rows
    }
    for name in sorted(original_conditions):
        original[name] = s29_local_runs._summary(
            original_rows,
            items,
            name,
            fallback_rows=none_rows,
        )
    original_selection = s29_methods._select(
        original,
        old["none"],
        {
            name: _parse_original(name)
            for name in original
        },
    )
    extended_conditions = {
        row["condition"] for row in extended_rows
    }
    extended = {
        name: s29_local_runs._summary(
            extended_rows,
            items,
            name,
            fallback_rows=none_rows,
        )
        for name in sorted(extended_conditions)
    }
    extended_selection = s29_methods._select(
        extended,
        old["none"],
        {
            name: (int(name.rsplit("m", 1)[1]),)
            for name in extended
        },
    )
    report = {
        "phase": "S30_CICM_grid",
        "none": old["none"],
        "original": original_selection,
        "extended": extended_selection,
        "metadata": {
            "code_commit": s20.code_commit(),
            "conditions": {
                "original": list(original),
                "extended": list(extended),
            },
            "physical_rows": {
                "original_extension": len(original_rows),
                "extended": len(extended_rows),
            },
            "aggregation": "CPU-only from completed private rows",
        },
    }
    _save(args.out, report)
    print(json.dumps(report, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--none-rows", type=Path, required=True)
    parser.add_argument("--s29-metrics", type=Path, required=True)
    parser.add_argument("--original-rows", type=Path, required=True)
    parser.add_argument("--extended-rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
