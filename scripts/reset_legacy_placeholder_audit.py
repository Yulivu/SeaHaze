#!/usr/bin/env python3
"""Count INVALID non-sealed legacy inputs; emit aggregate counts only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.invalid_legacy_audit import summarize


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any("seal" in part.lower() or "reserv" in part.lower() for part in args.items.resolve().parts):
        raise ValueError("legacy sealed input is not authorized")
    result = summarize(lambda: rows(args.items))
    descriptor = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
