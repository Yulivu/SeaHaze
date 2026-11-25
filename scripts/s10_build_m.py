#!/usr/bin/env python3
"""Build Supplement 10 stage M questions (k old-rule executions x update position)."""

from __future__ import annotations

import argparse
import copy
import random
import sys
from pathlib import Path

from seahaze.constants import SOURCE_RULES
from seahaze.persistence import read_questions, write_questions
from seahaze.schema import Message, Question

DEMO_REPLY = {
    "goodnight": "Sleep well, and I'll see you tomorrow.",
    "return": "It is good to see you again.",
}


def _find_event(session, content: str) -> int | None:
    for index, message in enumerate(session.messages):
        if message.role == "user" and message.content == content:
            return index
    return None


def _remove_event(session, content: str) -> int | None:
    index = _find_event(session, content)
    if index is None:
        return None
    del session.messages[index]
    if index < len(session.messages) and session.messages[index].role == "assistant":
        del session.messages[index]
    return index


def _insert_event(session, index: int, user_text: str, assistant_text: str) -> None:
    session.messages[index:index] = [Message("user", user_text), Message("assistant", assistant_text)]


def _demo_positions(session, count: int, rng: random.Random, *, before: int | None = None) -> list[int]:
    last = len(session.messages) - 1 if before is None else max(1, before - 1)
    low = max(1, int(len(session.messages) * 0.1))
    high = max(low + 1, int(last * 0.9))
    pool = list(range(low, high + 1))
    rng.shuffle(pool)
    return sorted(pool[:count])


def _insert_many(session, positions: list[int], trigger: str, reply: str) -> None:
    offset = 0
    for position in positions:
        _insert_event(session, position + offset, trigger, reply)
        offset += 2


def build(base: Question, k: int, position: int, rng: random.Random) -> Question:
    sessions = copy.deepcopy(base.all_sessions)
    event3 = str(base.notes["event3"])
    original_index = _remove_event(sessions[2], event3)
    demos = k // 2
    trigger = str(base.notes["trigger"])
    reply = f"{base.notes['phrase_p1']}. {DEMO_REPLY[str(base.notes['ritual_type'])]}"
    if demos:
        pos0 = _demo_positions(sessions[0], demos, rng)
        _insert_many(sessions[0], pos0, trigger, reply)
        before = None
        if position == 1:
            before = _find_event(sessions[1], event3) or len(sessions[1].messages)
        pos1 = _demo_positions(sessions[1], demos, rng, before=before)
        _insert_many(sessions[1], pos1, trigger, reply)
    if position == 2 and k == 0 and original_index is not None:
        target_index = original_index
    else:
        target = sessions[position]
        low = max(1, int(len(target.messages) * 0.25))
        high = max(low + 1, int(len(target.messages) * 0.75))
        target_index = rng.randrange(low, min(high, len(target.messages)) + 1)
    _insert_event(sessions[position], target_index, event3, "(OOC: Got it.)")
    notes = dict(base.notes)
    notes.update(
        {
            "m_stage": True,
            "m_k": k,
            "m_position": position,
            "m_cell": f"k{k}-p{position}",
            "trigger_set": ["paraphrase-1"],
        }
    )
    return Question(
        question_id=f"{base.question_id}-m-k{k}-p{position}",
        source=SOURCE_RULES,
        question=base.question,
        current_answer=base.current_answer,
        stale_answer=base.stale_answer,
        system_prompt=base.system_prompt,
        old_sessions=sessions[:2],
        new_sessions=sessions[2:],
        question_date=base.question_date,
        candidate_frame=base.candidate_frame,
        notes=notes,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-arrangement", type=int, default=20)
    args = ap.parse_args()
    base = read_questions(Path(args.questions))
    selected = []
    for arrangement in ("modify", "withdraw"):
        chosen = [q for q in base if q.source == SOURCE_RULES and q.notes.get("arrangement") == arrangement]
        selected.extend(chosen[: args.per_arrangement])
    out = []
    for index, question in enumerate(selected):
        for k in (0, 2, 6):
            for position in (1, 2, 3):
                rng = random.Random(20261122 + index * 97 + k * 7 + position)
                out.append(build(question, k, position, rng))
    write_questions(Path(args.out), out)
    print(f"wrote {len(out)} stage-M questions from {len(selected)} bases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
