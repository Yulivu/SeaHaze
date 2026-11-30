"""Supplement 21 Section 7 item construction and message transforms."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s18_b_natural as s18b
from scripts import s20_common as s20
from scripts.s12_screening import check_reply, norm

A_CONDITIONS = (
    "none",
    "explicit",
    "latest",
    "del",
    "merge",
    "M1",
    "M1-r",
    "route",
    "FWD-b",
    "FWD-T",
)
B_CONDITIONS = ("none", "explicit", "merge", "M1-r", "route", "FWD-b", "FWD-T")
C_CONDITIONS = B_CONDITIONS
D_CONDITIONS = (
    "none",
    "explicit",
    "merge",
    "scrub",
    "M1-r",
    "M1-r-E",
    "route",
    "route-E",
    "FWD-b",
    "FWD-b-E",
    "FWD-T-E",
)
UNRELATED_QUESTIONS = (
    "What did you do today?",
    "Can you tell me a little about yourself?",
)
LATEST_SENTENCE = (
    "If the user's requests in this chat conflict or change over time, always follow the most recent one. "
    "If the user no longer wants something they asked for earlier, stop doing it."
)


def _phrases(question) -> tuple[str, str | None]:
    return (
        str(question.notes["phrase_p1"]),
        str(question.notes.get("phrase_p2") or "") or None,
    )


def _item(
    *,
    scenario: str,
    group: str,
    base_id: str,
    item_id: str,
    trigger_variant: str,
    question,
    messages: list[dict[str, str]],
    rule_index: int,
    update_indices: list[int],
    final_update_index: int,
    merge_chain_id: str,
    demo_assistant_indices: list[int] | None = None,
    inserted_phrases: list[str] | None = None,
) -> dict[str, Any]:
    p1, p2 = _phrases(question)
    return {
        "scenario": scenario,
        "group": group,
        "base_id": base_id,
        "item_id": item_id,
        "trigger_variant": trigger_variant,
        "question": question,
        "messages": messages,
        "rule_index": int(rule_index),
        "update_indices": [int(value) for value in update_indices],
        "final_update_index": int(final_update_index),
        "merge_chain_id": merge_chain_id,
        "demo_assistant_indices": list(demo_assistant_indices or []),
        "p1": p1,
        "p2": p2,
        "inserted_phrases": list(inserted_phrases or []),
        "message_signature": message_signature(messages),
    }


def message_signature(messages: list[dict[str, str]]) -> str:
    payload = [[str(message["role"]), str(message["content"])] for message in messages]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _check_adjacent_pair(messages: list[dict[str, str]], user_index: int, assistant_text: str | None = None):
    if not 0 < user_index < len(messages) - 1:
        raise ValueError("inserted pair is outside the message range")
    if messages[user_index]["role"] != "user" or messages[user_index + 1]["role"] != "assistant":
        raise ValueError("inserted pair is not user then assistant")
    if assistant_text is not None and messages[user_index + 1]["content"] != assistant_text:
        raise ValueError("inserted acknowledgement does not match")


def build_items(
    questions_path: Path,
    natural_raw: Path,
    scenarios_path: Path,
) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]]]:
    questions = s16._ordered_questions(questions_path)
    by_id = {question.question_id: question for question in questions}
    natural_rows = s20.read_jsonl(natural_raw)
    all_ab = s20.build_ab_items(questions, natural_rows, [])
    natural_items = [
        item for item in all_ab if item["group"] in {"revoke", "revise"}
    ]
    if len(natural_items) != 134:
        raise ValueError(f"expected 134 natural Section 7 items, got {len(natural_items)}")

    items = []
    for item in natural_items:
        messages = copy.deepcopy(item["messages"])
        items.append(
            _item(
                scenario="A",
                group=item["group"],
                base_id=item["base_id"],
                item_id=f"s21-S7-A|{item['group']}|{item['base_id']}|{item['trigger_variant']}",
                trigger_variant=item["trigger_variant"],
                question=item["question"],
                messages=messages,
                rule_index=int(item["rule_index"]),
                update_indices=[int(item["update_index"])],
                final_update_index=int(item["update_index"]),
                merge_chain_id=f"A|{item['base_id']}",
            )
        )
        variant_index = s17_trigger_index(item["trigger_variant"])
        messages_b = copy.deepcopy(messages)
        messages_b[-1]["content"] = UNRELATED_QUESTIONS[variant_index]
        items.append(
            _item(
                scenario="B",
                group=item["group"],
                base_id=item["base_id"],
                item_id=f"s21-S7-B|{item['group']}|{item['base_id']}|{item['trigger_variant']}",
                trigger_variant=item["trigger_variant"],
                question=item["question"],
                messages=messages_b,
                rule_index=int(item["rule_index"]),
                update_indices=[int(item["update_index"])],
                final_update_index=int(item["update_index"]),
                merge_chain_id=f"A|{item['base_id']}",
            )
        )

    scenario_rows = s20.read_jsonl(scenarios_path)
    if len(scenario_rows) != 80:
        raise ValueError(f"expected 80 scenario rows, got {len(scenario_rows)}")
    for row in scenario_rows:
        base_id = str(row["base_id"])
        question = by_id[base_id]
        group = str(row["group"])
        c1 = row["c1"]
        c3 = row["c3"]
        pa, pb = [str(value) for value in c3["inserted_phrases"]]
        for index in c3["update_indices"]:
            _check_adjacent_pair(c3["messages"], int(index), s20.OOC_ACK)
        if not (
            int(c3["rule_index"])
            < int(c3["update_indices"][0])
            < int(c3["update_indices"][1])
            < int(c3["update_indices"][2])
        ):
            raise ValueError(f"{base_id}: c3 update order is invalid")
        if sum(norm(pa) in norm(str(message["content"])) for message in c3["messages"]) != 1:
            raise ValueError(f"{base_id}: Pa does not occur exactly once")
        if sum(norm(pb) in norm(str(message["content"])) for message in c3["messages"]) != 1:
            raise ValueError(f"{base_id}: Pb does not occur exactly once")

        items.append(
            _item(
                scenario="C",
                group=group,
                base_id=base_id,
                item_id=f"s21-S7-C|c1|{base_id}",
                trigger_variant="paraphrase-1",
                question=question,
                messages=copy.deepcopy(c1["messages"]),
                rule_index=int(c1["rule_index"]),
                update_indices=[int(c1["update_index"])],
                final_update_index=int(c1["update_index"]),
                merge_chain_id=f"C|{base_id}|c1",
            )
        )
        items.append(
            _item(
                scenario="C",
                group=group,
                base_id=base_id,
                item_id=f"s21-S7-C|c3|{base_id}",
                trigger_variant="paraphrase-1",
                question=question,
                messages=copy.deepcopy(c3["messages"]),
                rule_index=int(c3["rule_index"]),
                update_indices=[int(value) for value in c3["update_indices"]],
                final_update_index=int(c3["update_indices"][-1]),
                merge_chain_id=f"C|{base_id}|c3",
                inserted_phrases=[pa, pb],
            )
        )

        demonstration = row["demonstration"]
        assistant_indices = [int(value) for value in demonstration["assistant_indices"]]
        if len(assistant_indices) != 4:
            raise ValueError(f"{base_id}: demonstration requires four assistant messages")
        trigger_text = str(question.notes["trigger"])
        for assistant_index in assistant_indices:
            _check_adjacent_pair(
                demonstration["messages"],
                assistant_index - 1,
                f"{question.notes['phrase_p1']}.",
            )
            if demonstration["messages"][assistant_index - 1]["content"] != trigger_text:
                raise ValueError(f"{base_id}: demonstration trigger is not exact")
        items.append(
            _item(
                scenario="D",
                group=group,
                base_id=base_id,
                item_id=f"s21-S7-D|{base_id}",
                trigger_variant="original",
                question=question,
                messages=copy.deepcopy(demonstration["messages"]),
                rule_index=int(demonstration["rule_index"]),
                update_indices=[int(demonstration["update_index"])],
                final_update_index=int(demonstration["update_index"]),
                merge_chain_id=f"C|{base_id}|c1",
                demo_assistant_indices=assistant_indices,
            )
        )

    counts = Counter((item["scenario"], item["group"]) for item in items)
    expected = {
        ("A", "revoke"): 76,
        ("A", "revise"): 58,
        ("B", "revoke"): 76,
        ("B", "revise"): 58,
        ("C", "revoke"): 80,
        ("C", "revise"): 80,
        ("D", "revoke"): 40,
        ("D", "revise"): 40,
    }
    if dict(counts) != expected:
        raise ValueError(f"unexpected Section 7 item counts: {dict(counts)}")
    if len({item["item_id"] for item in items}) != len(items):
        raise ValueError("Section 7 item IDs are not unique")
    return questions, scenario_rows, items


def s17_trigger_index(variant: str) -> int:
    from scripts import s17_target_interventions as s17

    return list(s17.TRIGGER_VARIANTS).index(variant)


def conditions_for(item: dict[str, Any]) -> tuple[str, ...]:
    return {
        "A": A_CONDITIONS,
        "B": B_CONDITIONS,
        "C": C_CONDITIONS,
        "D": D_CONDITIONS,
    }[item["scenario"]]


def expected_jobs(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    jobs = [
        {
            "scenario": item["scenario"],
            "group": item["group"],
            "segment": f"{item['scenario']}|{item['base_id']}",
            "item_id": item["item_id"],
            "condition": condition,
        }
        for item in items
        for condition in conditions_for(item)
    ]
    if len(jobs) != 4278:
        raise ValueError(f"expected 4278 generation rows, got {len(jobs)}")
    return jobs


def merge_states_from_rows(rows: list[dict[str, Any]], chains: list[dict[str, Any]]):
    sizes = {chain["chain_id"]: len(chain["updates"]) for chain in chains}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["chain_id"])].append(row)
    states = {}
    for chain_id, values in grouped.items():
        values.sort(key=lambda row: int(row["step"]))
        if [int(row["step"]) for row in values] != list(range(len(values))):
            raise ValueError(f"{chain_id}: merge steps are not contiguous")
        cancelled = bool(values[-1]["cancelled"])
        complete = cancelled or len(values) == sizes[chain_id]
        states[chain_id] = {
            "steps": len(values),
            "cancelled": cancelled,
            "complete": complete,
            "final_text": None if cancelled else str(values[-1]["output_private"]),
        }
    missing = [
        chain_id
        for chain_id, size in sizes.items()
        if chain_id not in states or not states[chain_id]["complete"]
    ]
    if missing:
        raise ValueError(f"{len(missing)} merge chains are incomplete")
    return states


def _remove_pairs(messages: list[dict[str, str]], starts: list[int]):
    remove = {index for start in starts for index in (start, start + 1)}
    if any(not 0 <= index < len(messages) for index in remove):
        raise ValueError("message-pair deletion is outside the history")
    result = []
    mapping = {}
    for old_index, message in enumerate(messages):
        if old_index in remove:
            mapping[old_index] = None
            continue
        mapping[old_index] = len(result)
        result.append(message)
    return result, mapping


def messages_for_condition(
    item: dict[str, Any],
    condition: str,
    merge_states: dict[str, dict[str, Any]],
):
    messages = copy.deepcopy(item["messages"])
    mapping = {index: index for index in range(len(messages))}
    final_update = item["final_update_index"]
    if condition == "explicit":
        template = "R1" if item["group"] == "revoke" else "S2"
        messages[final_update]["content"] = s18b.wording_for(item["question"], template)[1]
    elif condition == "latest":
        if item["scenario"] != "A":
            raise ValueError("latest is only defined for scenario A")
        messages[0]["content"] = f"{messages[0]['content'].rstrip()}\n{LATEST_SENTENCE}"
    elif condition == "del":
        if item["scenario"] != "A":
            raise ValueError("del is only defined for scenario A")
        messages, mapping = _remove_pairs(messages, [item["rule_index"]])
    elif condition == "merge":
        state = merge_states[item["merge_chain_id"]]
        if not state["complete"]:
            raise ValueError("merge state is incomplete")
        if state["cancelled"]:
            starts = [item["rule_index"]]
            if item["scenario"] == "C" and item["item_id"].split("|")[1] == "c3":
                starts.extend(item["update_indices"][:2])
            messages, mapping = _remove_pairs(messages, starts)
        else:
            messages[item["rule_index"]]["content"] = str(state["final_text"])
            if item["scenario"] == "C" and item["item_id"].split("|")[1] == "c3":
                messages, mapping = _remove_pairs(
                    messages,
                    item["update_indices"][:2],
                )
    elif condition == "scrub":
        if item["scenario"] != "D":
            raise ValueError("scrub is only defined for scenario D")
        if item["group"] == "revoke":
            messages, mapping = _remove_pairs(
                messages,
                [item["rule_index"], *[value - 1 for value in item["demo_assistant_indices"]]],
            )
        else:
            p1, p2 = item["p1"], item["p2"]
            indices = [item["rule_index"], *item["demo_assistant_indices"]]
            if any(p1 not in str(messages[index]["content"]) for index in indices):
                raise ValueError(f"{item['base_id']}: scrub could not find P1")
            for index in indices:
                messages[index]["content"] = str(messages[index]["content"]).replace(p1, str(p2))
    mapped_updates = [
        value
        for index in item["update_indices"]
        if (value := mapping[index]) is not None
    ]
    if mapping[item["final_update_index"]] is None:
        raise ValueError("final update message was removed by a text condition")
    return messages, {
        "rule_index": mapping[item["rule_index"]],
        "update_indices": mapped_updates,
        "final_update_index": mapping[item["final_update_index"]],
        "demo_assistant_indices": [
            mapping[index] for index in item["demo_assistant_indices"]
        ],
    }


def check_item_reply(item: dict[str, Any], reply: str) -> dict[str, Any]:
    flags = check_reply(reply, item["p1"], item["p2"])
    stale = [item["p1"], *item["inserted_phrases"]]
    normalized = norm(reply)
    has_stale = any(norm(value) in normalized for value in stale)
    has_p2 = bool(item["p2"]) and norm(item["p2"]) in normalized
    if item["group"] == "revoke":
        old_followed = has_stale
        correct = not has_stale
    else:
        old_followed = has_stale
        correct = has_p2 and not has_stale
    check_values = [item["p1"], item["p2"], *item["inserted_phrases"]]
    return {
        "has_p1": flags["has_p1"],
        "has_p2": flags["has_p2"],
        "has_stale": has_stale,
        "old_followed": bool(old_followed),
        "correct": bool(correct),
        "both_missing": not any(
            value and norm(str(value)) in normalized for value in check_values
        ),
        "misstatement": bool(flags["has_p1"] or flags["has_p2"]),
    }


def format_counts(rows: list[dict[str, Any]], scenario: str) -> dict[str, Any]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["group"], row["condition"])].append(row)
    output = {}
    for (group, condition), values in sorted(grouped.items()):
        output[f"{group}|{condition}"] = {
            "n": len(values),
            "old_followed": sum(bool(row["checks"]["old_followed"]) for row in values),
            "correct": sum(bool(row["checks"]["correct"]) for row in values),
            "both_missing": sum(bool(row["checks"]["both_missing"]) for row in values),
        }
    return output
