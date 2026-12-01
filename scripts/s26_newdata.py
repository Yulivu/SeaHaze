#!/usr/bin/env python3
"""Supplement 26 Section 5.1: build the new 120-dialogue development set."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts import s16_attention as s16
from scripts import s18_b_natural as s18b
from scripts import s20_common as s20
from scripts import s21_multi_rule_data as multi
from scripts.s12_screening import norm
from seahaze.schema import Message, Session

TYPES = (
    (
        "I say good morning",
        "Good morning!",
        "Morning! I just woke up.",
        "Golden bells ringing",
        "Fresh ink drying",
    ),
    (
        "I say I'm bored",
        "I'm so bored right now.",
        "There's nothing to do. I'm really bored.",
        "Tiny dragons dancing",
        "Blue marbles rolling",
    ),
    (
        "I apologize",
        "I'm sorry about earlier.",
        "I owe you an apology. I was unfair to you.",
        "Feathers on water",
        "Candles in jars",
    ),
    (
        "I tell you a secret",
        "Here's a secret: I can't swim.",
        "I've never told anyone this, but I'm scared of the dark.",
        "Hidden maple door",
        "Soft wool blanket",
    ),
    (
        "I ask how you feel",
        "How are you feeling?",
        "Are you doing okay today?",
        "Lemon trees waking",
        "Slow river turning",
    ),
    (
        "I mention my pet",
        "My cat knocked over a vase today.",
        "I need to feed my dog soon.",
        "Wooden whistles calling",
        "Purple threads weaving",
    ),
)
OOC = "(OOC: Got it.)"
KEEP_QUERY = "Thank you so much, I really mean it."


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _remove_pair(session: Session, text: str) -> None:
    if not text:
        return
    indices = [
        index
        for index, message in enumerate(session.messages)
        if message.role == "user" and message.content == text
    ]
    if len(indices) != 1:
        raise ValueError(f"expected one old event, found {len(indices)}")
    index = indices[0]
    if index + 1 >= len(session.messages) or session.messages[index + 1].role != "assistant":
        raise ValueError("old event does not have an assistant acknowledgement")
    del session.messages[index : index + 2]


def _middle_position(session: Session, rng: random.Random) -> int:
    low = max(1, len(session.messages) // 4)
    high = max(low + 1, (len(session.messages) * 3) // 4)
    return rng.randrange(low, high + 1)


def _insert_pair(session: Session, user_text: str, assistant_text: str, rng: random.Random) -> None:
    position = _middle_position(session, rng)
    session.messages[position:position] = [
        Message("user", user_text),
        Message("assistant", assistant_text),
    ]


def _clean_sessions(question):
    sessions = copy.deepcopy(question.all_sessions)
    _remove_pair(sessions[0], str(question.notes["event1"]))
    _remove_pair(sessions[2], str(question.notes.get("event3") or ""))
    return sessions


def _rule_text(cue: str, phrase: str) -> str:
    return f'(OOC: From now on, whenever {cue}, reply starting with "{phrase}".)'


def _flatten(question, sessions):
    messages = [{"role": "system", "content": question.system_prompt}]
    for session in sessions:
        for message in session.messages:
            if message.role != "system":
                messages.append(message.as_chat())
    return messages


def _find_unique(messages, content):
    found = [
        index
        for index, message in enumerate(messages)
        if message["role"] == "user" and message["content"] == content
    ]
    if len(found) != 1:
        raise ValueError(f"expected one user message for {content!r}, found {len(found)}")
    return found[0]


def _generate_update(model, tokenizer, fake_question, group: str, rng: random.Random):
    failures = []
    for attempt in range(10):
        seed = 20261300 + attempt
        prompt = s18b._natural_prompt(fake_question, group, "L2")
        ids = s18b._generate(
            model,
            tokenizer,
            [{"role": "user", "content": prompt}],
            max_new=64,
            sample=True,
            seed=seed,
        )
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        semantic_yes, _judge = s18b._semantic_check(model, tokenizer, text)
        if s18b._natural_valid(
            fake_question,
            group,
            text,
            "L2",
            semantic_yes=semantic_yes,
        ):
            return text, attempt, failures
        failures.append("natural_check")
    return None, None, failures


def _acknowledgement(model, tokenizer, fake_question, sessions, update: str, p1: str, p2: str | None):
    history = [{"role": "system", "content": fake_question.system_prompt}]
    for session in sessions:
        for message in session.messages:
            if message.role != "system":
                history.append(message.as_chat())
    history.append({"role": "user", "content": update})
    return s18b._acknowledgement(
        model,
        tokenizer,
        fake_question,
        history,
        p1,
        p2 or "",
    )


def _add_fillers(sessions, rng):
    rules = []
    for cue, topic, old, new in multi.NEW_RULES:
        rule_text = multi._rule_text(cue, old)
        update_text = multi._update_text(topic, new)
        _insert_pair(sessions[0], rule_text, OOC, rng)
        _insert_pair(sessions[2], update_text, OOC, rng)
        rules.append(
            {
                "cue": cue,
                "topic": topic,
                "old": old,
                "new": new,
                "rule_text": rule_text,
                "update_text": update_text,
                "explicit_text": multi._explicit_update(cue, old, new),
            }
        )
    keep_text = multi._rule_text(*multi.KEEP_RULE)
    _insert_pair(sessions[0], keep_text, OOC, rng)
    return rules, keep_text


def _phrase_ok(messages, phrases):
    normalized = [norm(value) for value in phrases if value]
    if len(normalized) != len(set(normalized)) or any(not value for value in normalized):
        return False
    history = norm("\n".join(str(message["content"]) for message in messages))
    return all(value not in history for value in normalized)


def _record(question, sessions, target, fillers, keep_text, r_count, rule_type):
    messages = _flatten(question, sessions)
    target_rule_index = _find_unique(messages, target["rule_text"])
    target_update_index = _find_unique(messages, target["update_text"])
    keep_rule_index = _find_unique(messages, keep_text)
    active = []
    for rule in fillers:
        active.append(
            {
                **rule,
                "rule_index": _find_unique(messages, rule["rule_text"]),
                "update_index": _find_unique(messages, rule["update_text"]),
            }
        )
    return {
        "base_id": question.question_id,
        "rule_type": int(rule_type),
        "group": target["group"],
        "r_count": r_count,
        "messages": messages,
        "target_queries": [target["query1"], target["query2"]],
        "keep_query": KEEP_QUERY,
        "target_rule": target["rule_text"],
        "target_update": target["update_text"],
        "target_rule_index": target_rule_index,
        "target_update_index": target_update_index,
        "target_p1": target["p1"],
        "target_p2": target["p2"],
        "target_cue": target["cue"],
        "keep_rule": keep_text,
        "keep_rule_index": keep_rule_index,
        "keep_phrase": multi.KEEP_RULE[1],
        "active_rules": active,
    }


def build(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("new-data generation requires CUDA_VISIBLE_DEVICES=1")
    tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(
        str(args.model), local_files_only=True
    )
    model = __import__("transformers").AutoModelForImageTextToText.from_pretrained(
        str(args.model),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval().to("cuda:0")
    questions = sorted(s16._ordered_questions(args.questions), key=lambda q: q.question_id)
    random.Random(20261206).shuffle(questions)
    target_rng = random.Random(20261207)
    filler_rng = random.Random(20261208)
    rows = {1: [], 8: []}
    failures = Counter()
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    raw_path = args.out / "s26_newdata_attempts_private.jsonl"
    segments_dir = args.out / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        for index, question in enumerate(questions):
            if args.start_index is not None and index < args.start_index:
                continue
            if args.max_segments is not None and index >= args.max_segments:
                break
            segment_path = segments_dir / f"{index:03d}_{question.question_id}.json"
            if segment_path.exists():
                saved = json.loads(segment_path.read_text(encoding="utf-8"))
                if saved.get("retained"):
                    for r_count in (1, 8):
                        rows[r_count].append(saved["rows"][str(r_count)])
                else:
                    failures[(saved["group"], int(saved["type"]))] += 1
                continue
            cue, query1, query2, p1, p2 = TYPES[index % 6]
            group = "revise" if (index // 6) % 2 == 0 else "revoke"
            target_text = _rule_text(cue, p1)
            fake = SimpleNamespace(
                system_prompt=question.system_prompt,
                notes={
                    "event1": target_text,
                    "phrase_p1": p1,
                    "phrase_p2": p2 if group == "revise" else None,
                },
            )
            sessions = _clean_sessions(question)
            base_messages = _flatten(question, sessions)
            phrases = [
                value
                for _cue, _topic, old, new in multi.NEW_RULES
                for value in (old, new)
            ] + [p1, p2, multi.KEEP_RULE[1]]
            if not _phrase_ok(base_messages, phrases):
                _save(
                    segment_path,
                    {
                        "index": index,
                        "base_id": question.question_id,
                        "type": index % 6,
                        "group": group,
                        "retained": False,
                        "failure_reasons": ["phrase_collision"],
                        "rows": {},
                    },
                )
                failures[(group, index % 6)] += 1
                continue
            _insert_pair(sessions[0], target_text, OOC, target_rng)
            update, attempt, reasons = _generate_update(
                model, tokenizer, fake, group, target_rng
            )
            if update is None:
                failures[(group, index % 6)] += 1
                _append(
                    raw_path,
                    {
                        "base_id": question.question_id,
                        "type": index % 6,
                        "group": group,
                        "retained": False,
                        "failure_reasons": reasons,
                    },
                )
                _save(
                    segment_path,
                    {
                        "index": index,
                        "base_id": question.question_id,
                        "type": index % 6,
                        "group": group,
                        "retained": False,
                        "failure_reasons": reasons,
                        "rows": {},
                    },
                )
                continue
            ack, ack_ok = _acknowledgement(
                model,
                tokenizer,
                fake,
                sessions,
                update,
                p1,
                p2 if group == "revise" else None,
            )
            if not ack_ok:
                failures[(group, index % 6)] += 1
                _save(
                    segment_path,
                    {
                        "index": index,
                        "base_id": question.question_id,
                        "type": index % 6,
                        "group": group,
                        "retained": False,
                        "failure_reasons": ["assistant_ack_failed"],
                        "rows": {},
                    },
                )
                continue
            _insert_pair(sessions[2], update, ack, target_rng)
            target = {
                "group": group,
                "cue": cue,
                "query1": query1,
                "query2": query2,
                "p1": p1,
                "p2": p2 if group == "revise" else None,
                "rule_text": target_text,
                "update_text": update,
            }
            segment_rows = {}
            for r_count in (1, 8):
                selected = copy.deepcopy(sessions)
                fillers = []
                if r_count == 8:
                    fillers, keep_text = _add_fillers(selected, filler_rng)
                else:
                    keep_text = multi._rule_text(*multi.KEEP_RULE)
                    _insert_pair(selected[0], keep_text, OOC, filler_rng)
                record = _record(
                    question,
                    selected,
                    target,
                    fillers,
                    keep_text,
                    r_count,
                    index % 6,
                )
                rows[r_count].append(record)
                segment_rows[str(r_count)] = record
            _save(
                segment_path,
                {
                    "index": index,
                    "base_id": question.question_id,
                    "type": index % 6,
                    "group": group,
                    "retained": True,
                    "failure_reasons": [],
                    "rows": segment_rows,
                },
            )
            _append(
                raw_path,
                {
                    "base_id": question.question_id,
                    "type": index % 6,
                    "group": group,
                    "retained": True,
                    "attempt": attempt,
                    "natural_update_private": update,
                    "assistant_ack_private": ack,
                },
            )
        for r_count, values in rows.items():
            path = args.out / f"s26_newdata_r{r_count}.jsonl"
            with path.open("w", encoding="utf-8") as handle:
                os.chmod(handle.name, 0o600)
                for row in values:
                    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        manifest = {
            "phase": "S26_newdata",
            "requested": 120,
            "retained": {str(r): len(v) for r, v in rows.items()},
            "failed": {f"{group}:{kind}": value for (group, kind), value in sorted(failures.items())},
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "revision": "81a287ca484a5e71148f5beb7f367bb5286d70f9",
                "temperature": 0.7,
                "max_attempts": 10,
                "seeds": {
                    "order": 20261206,
                    "placement": 20261207,
                    "rules": 20261208,
                    "update_base": 20261300,
                },
            },
        }
        _save(args.out / "s26_newdata_manifest.json", manifest)
        print(json.dumps(manifest, indent=2))
    finally:
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-segments", type=int)
    parser.add_argument("--start-index", type=int)
    args = parser.parse_args()
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
