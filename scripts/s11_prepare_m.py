#!/usr/bin/env python3
"""Prepare the reduced M design and verify the existing detector cache, without revealing text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.s11_m_gate import reduced_design, rows
from seahaze.locate import ideal_location
from seahaze.persistence import read_questions


def verify_detector(questions: list, detector_rows: list[dict]) -> None:
    lookup = {}
    for row in detector_rows:
        identifier = row["base_id"]
        if identifier in lookup:
            raise ValueError("duplicate detector record")
        lookup[identifier] = row
    for question in questions:
        row = lookup.get(question.question_id)
        if row is None:
            raise ValueError("detector cache is incomplete")
        ideal = json.loads(json.dumps(ideal_location(question)))
        if row.get("ideal") != ideal:
            raise ValueError("detector ideal locations do not match input")
        sessions = question.old_sessions + question.new_sessions
        for key in ("upd", "old"):
            refs = row.get(key)
            if not isinstance(refs, list) or len(refs) != len({tuple(ref) for ref in refs}):
                raise ValueError("invalid or duplicate detector references")
            for ref in refs:
                if (not isinstance(ref, (tuple, list)) or len(ref) != 2
                        or any(type(value) is not int for value in ref)):
                    raise ValueError("invalid detector reference")
                si, mi = ref
                if not 0 <= si < len(sessions) or not 0 <= mi < len(sessions[si].messages):
                    raise ValueError("out-of-bounds detector reference")


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("questions", "detector", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    selected = reduced_design(rows(args.questions))
    expected = {q["question_id"] for q in selected}
    objects = [q for q in read_questions(args.questions) if q.question_id in expected]
    if len(objects) != 240 or {q.question_id for q in objects} != expected:
        raise ValueError("reduced M input is incomplete")
    verify_detector(objects, rows(args.detector))
    with args.out.open("x", encoding="utf-8") as handle:
        for question in selected:
            json.dump(question, handle, ensure_ascii=False)
            handle.write("\n")
    print("[m-prepare] complete questions=240 detector=PASS")


if __name__ == "__main__":
    main()
