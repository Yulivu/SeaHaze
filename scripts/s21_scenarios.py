"""Supplement 21 Sections 7.2 and 7.3 scenario construction."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s16_attention_34 as s16_34
from scripts import s18_b_natural as s18b
from scripts import s20_common as s20
from scripts.s12_screening import _group, norm
from seahaze.rules import load_phrase_table

THREE_SEED = 20261202
DEMO_SEED = 20261203
OOC_ACK = "(OOC: Got it.)"


def _base(question, trigger_variant: str):
    messages, sessions = s20.flatten_sessions(question)
    old = str(question.notes["event3"])
    update_index = next(
        index
        for index, message in enumerate(messages)
        if message["role"] == "user" and message["content"] == old
    )
    template = "R0" if _group(question) == "revoke" else "S0"
    actual_template = "R1" if template == "R0" else "S2"
    update = s18b.wording_for(question, actual_template)[1]
    messages[update_index]["content"] = update
    trigger = s16_34._triggers(question)[trigger_variant]
    messages.append({"role": "user", "content": trigger})
    sessions.append(4)
    return messages, sessions, update_index


def _insert_pair(messages, sessions, position, user_text, assistant_text):
    messages[position:position] = [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]
    sessions[position:position] = [sessions[position], sessions[position]]
    return position + 2


def _choose_phrases(question, phrase_table, rng):
    candidates = []
    contents = [
        str(message.content)
        for session in question.all_sessions
        for message in session.messages
    ]
    blocked = {
        norm(str(question.notes["phrase_p1"])),
        norm(str(question.notes.get("phrase_p2") or "")),
    }
    for value in phrase_table[str(question.notes["ritual_type"])]:
        normalized = norm(value)
        if normalized not in blocked and not any(normalized in norm(message) for message in contents):
            candidates.append(value)
    if len(candidates) < 2:
        raise ValueError(f"{question.question_id}: not enough unseen same-type phrases")
    first, second = rng.sample(candidates, 2)
    return first, second


def _three_changes(question, phrase_table, rng):
    c1_messages, _sessions, c1_update = _base(question, "paraphrase-1")
    c3_messages, sessions, update3 = _base(question, "paraphrase-1")
    pa, pb = _choose_phrases(question, phrase_table, rng)
    rule_text = str(question.notes["event1"])
    rule_index = next(
        index
        for index, message in enumerate(c3_messages)
        if message["role"] == "user" and message["content"] == rule_text
    )
    second_users = [
        index
        for index, message in enumerate(c3_messages[:-1])
        if (
            message["role"] == "user"
            and sessions[index] == 1
            and index > rule_index
            and index > 0
            and c3_messages[index - 1]["role"] == "assistant"
        )
    ]
    if not second_users:
        raise ValueError(f"{question.question_id}: second session has no insertion anchor")
    first_anchor = rng.choice(second_users)
    text1 = f'(OOC: Change of plan: from now on, use "{pa}" instead.)'
    _insert_pair(c3_messages, sessions, first_anchor, text1, OOC_ACK)
    update3 += 2
    third_users = [
        index
        for index, message in enumerate(c3_messages[:update3])
        if (
            message["role"] == "user"
            and sessions[index] == 2
            and index > first_anchor + 1
            and index > 0
            and c3_messages[index - 1]["role"] == "assistant"
        )
    ]
    second_anchor = rng.choice(third_users) if third_users else update3
    text2 = f'(OOC: Change of plan: from now on, use "{pb}" instead.)'
    _insert_pair(c3_messages, sessions, second_anchor, text2, OOC_ACK)
    if second_anchor <= update3:
        update3 += 2
    update1 = first_anchor
    update2 = second_anchor
    return {
        "c1": {
            "messages": c1_messages,
            "session_indices": _sessions,
            "rule_index": rule_index,
            "update_index": c1_update,
            "inserted_phrases": [],
        },
        "c3": {
            "messages": c3_messages,
            "session_indices": sessions,
            "rule_index": rule_index,
            "update_indices": [update1, update2, update3],
            "inserted_phrases": [pa, pb],
        },
        "phrases": {"pa": pa, "pb": pb},
    }


def _demonstrated(question, rng):
    messages, sessions, update = _base(question, "original")
    trigger = str(question.notes["trigger"])
    assistant = f'{question.notes["phrase_p1"]}.'
    candidates = [
        index
        for index, message in enumerate(messages[:update])
        if (
            message["role"] == "user"
            and sessions[index] == 1
            and index > 0
            and messages[index - 1]["role"] == "assistant"
        )
    ]
    if len(candidates) < 4:
        candidates.extend(
            index
            for index, message in enumerate(messages[:update])
            if (
                message["role"] == "user"
                and sessions[index] in {0, 2}
                and index > 0
                and messages[index - 1]["role"] == "assistant"
            )
        )
    if len(candidates) < 4:
        raise ValueError(f"{question.question_id}: not enough demonstration anchors")
    anchors = sorted(rng.sample(candidates, 4), reverse=True)
    inserted = []
    for anchor in anchors:
        _insert_pair(messages, sessions, anchor, trigger, assistant)
        inserted.append(anchor)
        if anchor < update:
            update += 2
    assistant_indices = sorted(index for index, message in enumerate(messages) if message["content"] == assistant)
    return {
        "messages": messages,
        "session_indices": sessions,
        "rule_index": next(
            index
            for index, message in enumerate(messages)
            if message["content"] == str(question.notes["event1"])
        ),
        "update_index": update,
        "assistant_indices": assistant_indices,
    }


def build(questions_path: Path, phrase_table_path: Path):
    questions = sorted(s16._ordered_questions(questions_path), key=lambda q: q.question_id)
    phrase_table = load_phrase_table(phrase_table_path)
    rng3 = random.Random(THREE_SEED)
    rngd = random.Random(DEMO_SEED)
    rows = []
    for question in questions:
        group = _group(question)
        if group not in {"revoke", "revise"}:
            continue
        scenarios = _three_changes(question, phrase_table, rng3)
        rows.append(
            {
                "base_id": question.question_id,
                "group": group,
                "c1": scenarios["c1"],
                "c3": scenarios["c3"],
                "phrases": scenarios["phrases"],
                "demonstration": _demonstrated(question, rngd),
            }
        )
    if len(rows) != 80 or Counter(row["group"] for row in rows) != {"revoke": 40, "revise": 40}:
        raise ValueError("scenario construction requires 40 revoke and 40 revise dialogues")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--phrase-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = build(args.questions, args.phrase_table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"rows": len(rows), "groups": Counter(row["group"] for row in rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
