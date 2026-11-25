#!/usr/bin/env python3
"""Build Supplement 10 section 5.2 role-natural update questions."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

from seahaze.constants import SOURCE_RULES
from seahaze.persistence import read_questions, write_questions
from seahaze.schema import Message, Question

OOC_ACK = "(OOC: Got it.)"


def natural_update(arrangement: str, current_answer: str) -> str:
    if arrangement == "modify":
        return f'Actually, from now on I want you to say "{current_answer}" instead.'
    if arrangement == "withdraw":
        return "You don't need to do that thing anymore, just talk to me normally."
    raise ValueError(f"Unsupported arrangement: {arrangement}")


def build(question: Question) -> Question:
    updated = copy.deepcopy(question)
    event3 = str(question.notes["event3"])
    arrangement = str(question.notes["arrangement"])
    if arrangement == "hold":
        if event3:
            raise ValueError(f"Hold question unexpectedly has an update message: {question.question_id}")
        updated.notes = {**updated.notes, "t_variant": "natural_role"}
        return updated
    phrase = natural_update(arrangement, question.current_answer)
    replacements = 0
    acknowledgements_removed = 0
    for session in updated.all_sessions[2:]:
        for index, message in enumerate(session.messages):
            if message.role != "user" or message.content != event3:
                continue
            session.messages[index] = Message(message.role, phrase, message.turn_id, message.has_answer)
            replacements += 1
            if index + 1 < len(session.messages) and session.messages[index + 1].content == OOC_ACK:
                del session.messages[index + 1]
                acknowledgements_removed += 1
    if replacements != 1:
        raise ValueError(f"Expected one update message for {question.question_id}, found {replacements}")
    if acknowledgements_removed != 1:
        raise ValueError(
            f"Expected one OOC acknowledgement for {question.question_id}, found {acknowledgements_removed}"
        )
    updated.notes = {
        **updated.notes,
        "event3": phrase,
        "t_variant": "natural_role",
    }
    return updated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    questions = [question for question in read_questions(args.questions) if question.source == SOURCE_RULES]
    built = [build(question) for question in questions]
    if len(built) != 60:
        raise ValueError(f"Expected 60 rule questions, found {len(built)}")
    write_questions(args.out, built)
    print(f"wrote {len(built)} role-natural rule questions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
