#!/usr/bin/env python3
"""Supplement 22 Section 5.1: natural update plus multiple rules."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

from scripts import s17_target_interventions as s17
from scripts import s21_multi_rule_data as multi
from scripts import s21_section7_data as data
from scripts.s12_screening import norm

SEED = 20261205
OOC = multi.OOC
KEEP_QUERY = "Thank you so much, I really mean it."
R_COUNTS = (1, 4, 8)


def _alternates(messages):
    dialogue = [message for message in messages if message["role"] != "system"]
    return bool(dialogue) and all(
        left["role"] != right["role"]
        for left, right in zip(dialogue, dialogue[1:], strict=False)
    )


def _insertion_violation(messages, inserted_texts):
    for index, message in enumerate(messages):
        if message.get("_s22_inserted"):
            if message["role"] not in {"user", "assistant"}:
                return f"inserted_role_{index}"
        if message.get("_s22_inserted") and message["role"] == "user":
            if message["content"] not in inserted_texts:
                return f"unknown_inserted_user_{index}"
            if index + 1 >= len(messages):
                return f"missing_pair_{index}"
            if messages[index + 1].get("_s22_inserted") is not True:
                return f"assistant_not_inserted_{index}"
            if messages[index + 1] != {
                "role": "assistant",
                "content": OOC,
                "_s22_inserted": True,
            }:
                return f"bad_pair_{index}"
            if index > 0 and messages[index - 1]["role"] == "user":
                return f"preceding_user_{index}"
        if message.get("_s22_inserted") and message["role"] == "assistant":
            if message["content"] != OOC:
                return f"bad_ack_{index}"
            if index + 1 < len(messages) and messages[index + 1]["role"] == "assistant":
                return f"following_assistant_{index}"
    return None


def _inserted_pairs_are_clean(messages, inserted_texts):
    return _insertion_violation(messages, inserted_texts) is None


def _find_unique(messages, role, content):
    found = [
        index
        for index, message in enumerate(messages)
        if message["role"] == role and message["content"] == content
    ]
    if len(found) != 1:
        raise ValueError(f"expected one {role} message, found {len(found)}")
    return found[0]


def _insert_events(messages, events):
    grouped = {}
    for position, order, pair in events:
        grouped.setdefault(int(position), []).append((int(order), pair))
    result = []
    for index, message in enumerate(messages):
        for _order, pair in sorted(grouped.get(index, [])):
            result.extend(pair)
        result.append(message)
    return result


def _phrase_check(inserted_phrases, original_messages, p1, p2):
    normalized = [norm(value) for value in inserted_phrases]
    if any(not value for value in normalized):
        return False
    if len(normalized) != len(set(normalized)):
        return False
    blocked = {norm(p1), norm(p2)}
    if any(value in blocked for value in normalized):
        return False
    original = "\n".join(norm(str(message["content"])) for message in original_messages)
    return all(value not in original for value in normalized)


def _target_item(items_by_base, base_id):
    candidates = [
        item
        for item in items_by_base.get(base_id, [])
        if item["scenario"] == "A"
    ]
    if not candidates:
        raise ValueError(f"{base_id}: missing scenario A item")
    return candidates[0]


def _build_one(item, rng):
    messages = [dict(message) for message in item["messages"]]
    evaluation = messages[-1]
    if evaluation["role"] != "user":
        raise ValueError(f"{item['base_id']}: last A message is not the evaluation query")
    history = messages[:-1]
    update_index = int(item["final_update_index"])
    update_ack_index = update_index + 1
    if update_ack_index >= len(history) or history[update_ack_index]["role"] != "assistant":
        raise ValueError(f"{item['base_id']}: natural update has no assistant reply")

    post_update_users = [
        index
        for index, message in enumerate(history)
        if (
            index > update_ack_index
            and message["role"] == "user"
            and index > 0
            and history[index - 1]["role"] == "assistant"
        )
    ]
    if len(post_update_users) < 8:
        return None, "fewer_than_eight_post_update_user_messages"
    half = len(post_update_users) // 2
    if half == 0 or len(post_update_users) - half == 0:
        return None, "empty_anchor_partition"
    rule_anchors = [rng.choice(post_update_users[:half]) for _ in range(len(multi.NEW_RULES) + 1)]
    update_anchors = [
        rng.choice(post_update_users[half:]) for _ in range(len(multi.NEW_RULES))
    ]

    named = []
    events_all = []
    for index, (cue, topic, old, new) in enumerate(multi.NEW_RULES):
        rule_text = multi._rule_text(cue, old)
        update_text = multi._update_text(topic, new)
        named.append(
            {
                "kind": "new",
                "index": index,
                "cue": cue,
                "topic": topic,
                "old": old,
                "new": new,
                "rule_text": rule_text,
                "update_text": update_text,
                "explicit_text": multi._explicit_update(cue, old, new),
            }
        )
        events_all.append(
            (
                rule_anchors[index],
                index,
                [
                    {"role": "user", "content": rule_text, "_s22_inserted": True},
                    {"role": "assistant", "content": OOC, "_s22_inserted": True},
                ],
            )
        )
        events_all.append(
            (
                update_anchors[index],
                100 + index,
                [
                    {"role": "user", "content": update_text, "_s22_inserted": True},
                    {"role": "assistant", "content": OOC, "_s22_inserted": True},
                ],
            )
        )
    keep_text = multi._rule_text(*multi.KEEP_RULE)
    events_all.append(
        (
            rule_anchors[-1],
            999,
            [
                {"role": "user", "content": keep_text, "_s22_inserted": True},
                {"role": "assistant", "content": OOC, "_s22_inserted": True},
            ],
        )
    )

    all_phrases = [
        value
        for _cue, _topic, old, new in multi.NEW_RULES
        for value in (old, new)
        if value
    ] + [multi.KEEP_RULE[1]]
    if not _phrase_check(
        all_phrases,
        messages,
        str(item["p1"]),
        str(item["p2"] or ""),
    ):
        return None, "inserted_phrase_collision"

    target_rule_index = int(item["rule_index"])
    if not target_rule_index < update_index:
        return None, "target_rule_not_before_natural_update"

    rows = []
    for r_count in R_COUNTS:
        selected_rules = named[: r_count - 1]
        selected_events = []
        selected_ids = {record["index"] for record in selected_rules}
        for event in events_all:
            _position, order, _pair = event
            is_selected_update = 100 <= order < 100 + len(multi.NEW_RULES) and (
                order - 100 in selected_ids
            )
            if order == 999 or is_selected_update or order in selected_ids:
                selected_events.append(event)
        built = _insert_events(history, selected_events)
        built.append(evaluation)
        inserted_texts = {
            value
            for record in selected_rules
            for value in (record["rule_text"], record["update_text"])
        } | {keep_text}
        violation = _insertion_violation(built, inserted_texts)
        if violation is not None:
            return None, violation

        built_update_index = _find_unique(built, "user", str(item["messages"][update_index]["content"]))
        if not target_rule_index < built_update_index:
            return None, "target_rule_order_changed"

        active = []
        for record in selected_rules:
            rule_index = _find_unique(built, "user", record["rule_text"])
            inserted_update = _find_unique(built, "user", record["update_text"])
            if rule_index >= inserted_update:
                return None, "rule_not_before_its_update"
            active.append(
                {
                    **record,
                    "rule_index": rule_index,
                    "update_index": inserted_update,
                }
            )
        keep_index = _find_unique(built, "user", keep_text)
        if any(index <= update_ack_index for index in [keep_index, *[
            value["rule_index"] for value in active
        ], *[value["update_index"] for value in active]]):
            return None, "new_rule_was_inserted_before_natural_update"

        rows.append(
            {
                "base_id": item["base_id"],
                "group": item["group"],
                "r_count": r_count,
                "messages": built,
                "target_rule_index": target_rule_index,
                "target_update_index": built_update_index,
                "target_rule": str(item["messages"][target_rule_index]["content"]),
                "target_update": str(item["messages"][built_update_index]["content"]),
                "target_p1": str(item["p1"]),
                "target_p2": str(item["p2"] or "") or None,
                "target_cue": str(item["question"].notes["trigger"]),
                "target_queries": list(s17._trigger_map(item["question"]).values()),
                "keep_rule_index": keep_index,
                "keep_rule": keep_text,
                "keep_phrase": multi.KEEP_RULE[1],
                "active_rules": active,
            }
        )
    if any(len(row["target_queries"]) != 2 for row in rows):
        return None, "target_query_count_is_not_two"
    return rows, None


def build(questions_path: Path, natural_raw: Path, scenarios_path: Path):
    items = data.build_items(questions_path, natural_raw, scenarios_path)[2]
    by_base = {}
    for item in items:
        if item["scenario"] == "A":
            by_base.setdefault(str(item["base_id"]), []).append(item)
    base_ids = sorted(by_base)
    if len(base_ids) != 67:
        raise ValueError(f"expected 67 natural base dialogues, got {len(base_ids)}")

    rng = random.Random(SEED)
    rows = []
    skipped = []
    for base_id in base_ids:
        item = _target_item(by_base, base_id)
        built, reason = _build_one(item, rng)
        if reason is not None:
            skipped.append({"base_id": base_id, "group": item["group"], "reason": reason})
            continue
        rows.extend(built)

    counts = Counter((row["group"], row["r_count"]) for row in rows)
    expected_bases = Counter(
        (item["group"], base_id)
        for base_id, values in by_base.items()
        for item in [values[0]]
    )
    kept_bases = Counter((row["group"], row["base_id"]) for row in rows if row["r_count"] == 1)
    skipped_bases = {(entry["group"], entry["base_id"]) for entry in skipped}
    if set(kept_bases) != set(expected_bases) - skipped_bases:
        raise ValueError("scenario F kept-base accounting is inconsistent")
    kept_group_counts = Counter(group for group, _base in kept_bases)
    for group in ("revoke", "revise"):
        for r_count in R_COUNTS:
            if counts[(group, r_count)] != kept_group_counts[group]:
                raise ValueError(f"scenario F count mismatch for {group} R={r_count}")
    return rows, {
        "source_bases": len(base_ids),
        "kept_bases": len(kept_bases),
        "skipped": skipped,
        "kept_by_group": dict(Counter(group for group, _base in kept_bases)),
        "rows": len(rows),
        "questions_per_r": len(kept_bases) * 3,
        "counts_by_group_r": {
            f"{group}|R{r_count}": counts[(group, r_count)]
            for group in ("revoke", "revise")
            for r_count in R_COUNTS
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, summary = build(args.questions, args.natural_raw, args.scenarios)
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out.parent, 0o700)
    descriptor = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
