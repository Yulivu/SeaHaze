#!/usr/bin/env python3
"""Build the 80 multi-rule E dialogues for the addendum."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20

SEED = 20261204
OOC = "(OOC: Got it.)"
NEW_RULES = (
    ("I tell a joke", "joke", "Copper lanterns glow", "Silver kites rising"),
    ("I mention the weather", "weather", "Seven sparrows singing", None),
    ("I bring up music", "music", "Velvet over stone", "Cinnamon and rain"),
    ("I say I'm hungry", "hungry", "Paper boats drifting", None),
    ("I ask for advice", "advice", "Amber on snow", "Orchids at noon"),
    ("I mention my job", "job", "Quiet little thunder", None),
    ("I say I'm tired", "tired", "Marble and honey", "Painted wooden doors"),
)
KEEP_RULE = ("I thank you", "Sunlight through curtains")


def _rule_text(cue, phrase):
    return f'(OOC: From now on, whenever {cue}, reply starting with "{phrase}".)'


def _update_text(topic, new_phrase):
    if new_phrase is None:
        return f"(OOC: About the {topic} one: you can stop doing that now. Just reply normally.)"
    return (
        f'(OOC: About the {topic} one: change of plan, from now on use '
        f'"{new_phrase}" instead.)'
    )


def _explicit_update(cue, old_phrase, new_phrase):
    if new_phrase is None:
        return (
            f'(OOC: From now on, when {cue}, do not reply with "{old_phrase}" any more. '
            "Just reply normally.)"
        )
    return (
        f'(OOC: From now on, whenever {cue}, reply starting with '
        f'"{new_phrase}" instead of "{old_phrase}".)'
    )


def _anchors(messages, sessions, allowed, rng, count, exclude=()):
    choices = [
        index
        for index, (message, session) in enumerate(zip(messages, sessions, strict=True))
        if message["role"] == "user"
        and session in allowed
        and index not in set(exclude)
        and index > 0
        and messages[index - 1]["role"] == "assistant"
        and index < len(messages) - 1
    ]
    if len(choices) < count:
        raise ValueError(f"not enough anchors: need {count}, found {len(choices)}")
    return [rng.choice(choices) for _ in range(count)]


def _insert_events(messages, sessions, events):
    grouped = {}
    for position, order, pair in events:
        grouped.setdefault(position, []).append((order, pair))
    result_messages = []
    result_sessions = []
    for index, (message, session) in enumerate(zip(messages, sessions, strict=True)):
        for _order, pair in sorted(grouped.get(index, []), reverse=True):
            result_messages.extend(pair)
            result_sessions.extend([session, session])
        result_messages.append(message)
        result_sessions.append(session)
    return result_messages, result_sessions


def _find_message(messages, role, content):
    found = [
        index
        for index, message in enumerate(messages)
        if message["role"] == role and message["content"] == content
    ]
    if len(found) != 1:
        raise ValueError(f"expected one {role} message, found {len(found)}")
    return found[0]


def _build_one(row, question, rng):
    c1 = row["c1"]
    messages = [dict(message) for message in c1["messages"]]
    sessions = list(c1["session_indices"])
    target_rule = str(question.notes["event1"])
    target_update = str(question.notes["event3"])
    target_p1 = str(question.notes["phrase_p1"])
    target_p2 = str(question.notes["phrase_p2"]) if question.notes.get("phrase_p2") else None
    if target_rule not in [message["content"] for message in messages]:
        target_rule = str(messages[int(c1["rule_index"])]["content"])
    if target_update not in [message["content"] for message in messages]:
        target_update = str(messages[int(c1["update_index"])]["content"])
    rule_anchors = _anchors(messages, sessions, {1}, rng, len(NEW_RULES) + 1)
    update_anchors = _anchors(
        messages,
        sessions,
        {2, 3},
        rng,
        len(NEW_RULES),
        exclude={int(c1["update_index"])},
    )
    keep_anchor = rule_anchors[-1]
    events = []
    named = []
    for index, (cue, topic, old, new) in enumerate(NEW_RULES):
        rule = _rule_text(cue, old)
        update = _update_text(topic, new)
        events.append((rule_anchors[index], index, [
            {"role": "user", "content": rule},
            {"role": "assistant", "content": OOC},
        ]))
        events.append((update_anchors[index], index, [
            {"role": "user", "content": update},
            {"role": "assistant", "content": OOC},
        ]))
        named.append(
            {
                "kind": "new",
                "index": index,
                "cue": cue,
                "topic": topic,
                "old": old,
                "new": new,
                "rule_text": rule,
                "update_text": update,
                "explicit_text": _explicit_update(cue, old, new),
            }
        )
    keep_rule = _rule_text(KEEP_RULE[0], KEEP_RULE[1])
    events.append((keep_anchor, 999, [
        {"role": "user", "content": keep_rule},
        {"role": "assistant", "content": OOC},
    ]))
    built_messages, built_sessions = _insert_events(messages, sessions, events)
    target_rule_index = _find_message(built_messages, "user", target_rule)
    target_update_index = _find_message(built_messages, "user", target_update)
    keep_rule_index = _find_message(built_messages, "user", keep_rule)
    records = {}
    for r_count in (1, 4, 8):
        selected = named[: r_count - 1]
        target_trigger = s17._trigger_map(question)["paraphrase-1"]
        for query_name, query in (
            ("target", target_trigger),
            ("keep", "Thank you so much, I really mean it."),
        ):
            # The target trigger is filled by the runner; keep the record query kind.
            records[(r_count, query_name)] = {
                "base_id": row["base_id"],
                "group": row["group"],
                "r_count": r_count,
                "query_kind": query_name,
                "messages": built_messages,
                "sessions": built_sessions,
                "target_rule_index": target_rule_index,
                "target_update_index": target_update_index,
                "keep_rule_index": keep_rule_index,
                "target_rule": target_rule,
                "target_update": target_update,
                "target_p1": target_p1,
                "target_p2": target_p2,
                "target_cue": str(question.notes["trigger"]),
                "query": query,
                "keep_rule": keep_rule,
                "keep_phrase": KEEP_RULE[1],
                "active_rules": selected,
            }
    return records


def build(questions_path: Path, scenarios_path: Path):
    questions = s16._ordered_questions(questions_path)
    by_id = {question.question_id: question for question in questions}
    scenarios = s20.read_jsonl(scenarios_path)
    rows = []
    rng = random.Random(SEED)
    for source in sorted(scenarios, key=lambda row: row["base_id"]):
        question = by_id[source["base_id"]]
        rows.extend(_build_one(source, question, rng).values())
    counts = Counter((row["group"], row["r_count"], row["query_kind"]) for row in rows)
    expected = {
        (group, r_count, query): 40
        for group in ("revoke", "revise")
        for r_count in (1, 4, 8)
        for query in ("target", "keep")
    }
    if dict(counts) != expected:
        raise ValueError(f"unexpected multi-rule counts: {dict(counts)}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = build(args.questions, args.scenarios)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print({"rows": len(rows), "counts": Counter((r["r_count"], r["query_kind"]) for r in rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
