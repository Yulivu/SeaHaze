#!/usr/bin/env python3
"""Freeze Supplement 26 theta2 from the stored B dependence rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.s26_d16_core import theta2_from_b


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b-d", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("refusing to overwrite theta2")
    value = theta2_from_b(args.b_d)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"theta2": value, "max_fire": 6}) + "\n", encoding="utf-8")
    print(args.out.read_text(encoding="utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
