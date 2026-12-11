#!/usr/bin/env python3
"""Check fresh dev3 source compatibility without writing or printing text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seahaze.reset.fresh_assembly import has_fresh_turn_boundaries
from seahaze.reset.fresh_source import load_fresh_dev3_sources


def inspect_sources(*, source_path, id_path):
    ids = [json.loads(line) for line in Path(id_path).read_bytes().splitlines()]
    sources, rejected = load_fresh_dev3_sources(source_path=source_path, id_path=id_path, selected_ids=ids)
    alternating = [messages for messages in sources.values()
                   if all(messages[i]["role"] != messages[i + 1]["role"]
                          for i in range(1, len(messages) - 1))]
    return {"dev3_ids": len(ids), "source_usable": len(sources), "source_rejected": len(rejected),
            "usable_alternating_turns": len(alternating),
            "alternating_starts_user": sum(messages[1]["role"] == "user" for messages in alternating),
            "alternating_complete_turns": sum(messages[1]["role"] == "user" and messages[-1]["role"] == "assistant"
                                              for messages in alternating),
            "alternating_both_roles": sum(has_fresh_turn_boundaries(messages) for messages in alternating)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect_sources(source_path=args.source, id_path=args.ids)), flush=True)


if __name__ == "__main__":
    main()
