from __future__ import annotations

import json
import re
import string
from collections.abc import Iterable
from pathlib import Path

from seahaze.schema import Message, Session

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_answer(text: str) -> str:
    lowered = text.casefold().translate(str.maketrans("", "", string.punctuation))
    return " ".join(lowered.split())


def answers_distinct(left: str, right: str) -> bool:
    a, b = normalize_answer(left), normalize_answer(right)
    return bool(a and b and a != b and a not in b and b not in a)


def word_count(text: str) -> int:
    return len(text.split())


def jaccard(left: str, right: str) -> float:
    a = set(_WORD_RE.findall(left.casefold()))
    b = set(_WORD_RE.findall(right.casefold()))
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def session_as_text(session: Session) -> str:
    lines = [f"[Session date: {session.date}]"]
    for message in session.messages:
        name = "User" if message.role == "user" else "Assistant"
        lines.append(f"{name}: {message.content}")
    return "\n".join(lines)


def sessions_as_text(sessions: Iterable[Session], person: str | None = None) -> str:
    lines: list[str] = []
    for session in sessions:
        lines.append(f"[Session date: {session.date}]")
        for message in session.messages:
            if message.role == "system":
                continue
            if message.role == "user":
                name = "User"
            else:
                name = person or "Assistant"
            lines.append(f"{name}: {message.content}")
        lines.append("")
    return "\n".join(lines).strip()


def merge_adjacent_messages(messages: Iterable[Message]) -> list[Message]:
    merged: list[Message] = []
    for message in messages:
        if merged and merged[-1].role == message.role:
            previous = merged[-1]
            merged[-1] = Message(
                role=previous.role,
                content=f"{previous.content}\n{message.content}".strip(),
                has_answer=previous.has_answer or message.has_answer,
            )
        else:
            merged.append(message)
    return merged


def read_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> Iterable[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=True, indent=2, sort_keys=True)
        handle.write("\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            handle.write("\n")
