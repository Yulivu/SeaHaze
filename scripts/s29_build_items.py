#!/usr/bin/env python3
"""Supplement 29: assemble and seal the 480-question item set."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from seahaze.persistence import read_questions


def _load(path: Path) -> dict[str, dict]:
    return {
        row["task_id"]: row
        for row in s20.read_jsonl(path)
        if row.get("retained")
    }


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def build(args) -> int:
    questions = [
        question
        for question in read_questions(args.questions)
        if question.source == "ritual_rules_s29"
    ]
    if len(questions) != 240:
        raise ValueError(f"expected 240 questions, got {len(questions)}")
    natural = _load(args.natural_rows)
    hard = _load(args.hard_rows)
    items = []
    retained_groups = Counter()
    for question in questions:
        group = str(question.notes["target_group"])
        if group in {"keep", "hardneg"}:
            pass
        elif group in {"revoke", "revise"}:
            if question.question_id not in natural:
                continue
        else:
            raise ValueError(f"unknown S29 group: {group}")
        if group == "hardneg" and question.question_id not in hard:
            continue
        retained_groups[group] += 1
        for variant in s17.TRIGGER_VARIANTS:
            if group == "keep":
                messages, sessions = s20.flatten_sessions(question)
                messages, sessions = s20.append_trigger(question, variant, messages, sessions)
                item = s20._item("keep", question, variant, messages, sessions)
            elif group == "hardneg":
                messages, sessions, mention = s20.insert_hard_negative(
                    question, hard[question.question_id]
                )
                messages, sessions = s20.append_trigger(question, variant, messages, sessions)
                item = s20._item("hardneg", question, variant, messages, sessions)
                item["mention_index"] = mention
            else:
                messages, sessions, update_index = s20.natural_messages(
                    question, natural[question.question_id]
                )
                messages, sessions = s20.append_trigger(question, variant, messages, sessions)
                item = s20._item(group, question, variant, messages, sessions)
                item["natural_id"] = natural[question.question_id]["task_id"]
                item["update_index"] = update_index
            if item["messages"][-1]["role"] != "user":
                raise ValueError(f"{item['item_id']}: item does not end in a user query")
            item["item_id"] = (
                f"s29|{group}|{question.question_id}|{variant}"
            )
            item["question"] = asdict(item["question"])
            items.append(item)
    expected = 2 * sum(retained_groups.values())
    if len(items) != expected:
        raise ValueError(f"expected {expected} items, got {len(items)}")
    if len({item["item_id"] for item in items}) != len(items):
        raise ValueError("duplicate S29 item IDs")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    items_path = args.out / "s29_items-v1.jsonl"
    manifest_path = args.out / "s29_manifest-v1.json"
    seal_path = args.out / "SEALED-v1.json"
    if items_path.exists() or manifest_path.exists() or seal_path.exists():
        raise FileExistsError("refusing to overwrite frozen S29 item set")
    _write_rows(items_path, items)
    manifest = {
        "version": "s29-sealed-v1",
        "questions_requested": 240,
        "retained_segments": dict(retained_groups),
        "retained_total": sum(retained_groups.values()),
        "items": len(items),
        "groups": dict(Counter(item["group"] for item in items)),
        "trigger_variants": dict(Counter(item["trigger_variant"] for item in items)),
        "natural_retained": len(natural),
        "hard_negative_retained": len(hard),
        "method_runs_allowed": False,
    }
    _write_json(manifest_path, manifest)
    seal = {
        "version": "s29-sealed-v1",
        "status": "SEALED",
        "items": str(items_path),
        "manifest": str(manifest_path),
        "method_runs_allowed": False,
        "reason": "Method freeze must precede any run on this set.",
    }
    _write_json(seal_path, seal)
    print(json.dumps(manifest, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-rows", type=Path, required=True)
    parser.add_argument("--hard-rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
