#!/usr/bin/env python3
"""Map full-history detector references to the retained last-eight message indices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from seahaze.persistence import read_questions


def map_one(full, last8, detector: dict) -> dict:
    if full.question_id != last8.question_id or len(last8.all_sessions) != 1:
        raise ValueError("last-eight question does not match its full-history base")
    flattened = [((s, t), message) for s, session in enumerate(full.all_sessions)
                 for t, message in enumerate(session.messages) if message.role != "system"]
    kept = flattened[-8:]
    if [m for _, m in kept] != last8.all_sessions[0].messages:
        raise ValueError(f"last-eight messages differ: {full.question_id}")
    remap = {ref: (0, i) for i, (ref, _) in enumerate(kept)}
    result = {"base_id": full.question_id}
    for key in ("upd", "old"):
        result[key] = [list(remap[tuple(ref)]) for ref in detector[key] if tuple(ref) in remap]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--last8", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    full = {q.question_id: q for q in read_questions(args.full)}
    last8 = {q.question_id: q for q in read_questions(args.last8)}
    if not full or full.keys() != last8.keys():
        raise ValueError("full and last-eight question IDs do not match")
    detector = {}
    with args.detector.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if row["base_id"] in detector:
                    raise ValueError(f"duplicate detector ID {row['base_id']}")
                detector[row["base_id"]] = row
    if full.keys() - detector.keys():
        raise ValueError("detector does not cover all questions")
    mapped = [map_one(full[key], last8[key], detector[key]) for key in full]
    if args.out.exists():
        existing = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines() if line.strip()]
        if existing != mapped:
            raise ValueError("existing last-eight detector differs; refusing to overwrite")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as handle:
            for row in mapped:
                handle.write(json.dumps(row) + "\n")
    print(f"mapped {len(mapped)} last-eight detector records to {args.out}")


if __name__ == "__main__":
    main()
