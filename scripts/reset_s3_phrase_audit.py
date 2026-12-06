#!/usr/bin/env python3
"""Audit the ReSet phrase table against frozen PIPPA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seahaze.data import _pippa_turns
from seahaze.reset.phrases import audit_phrase_table, load_phrase_table


def run(args) -> int:
    table = load_phrase_table(args.table)
    messages = []
    with args.pippa.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            messages.extend(turn.content for turn in _pippa_turns(record))
    report = audit_phrase_table(table, messages)
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "issue_count": report["issue_count"]}, indent=2))
    return 0 if report["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--pippa", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
