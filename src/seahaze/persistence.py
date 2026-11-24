from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from seahaze.schema import Message, Question, Session
from seahaze.text import read_jsonl, write_jsonl


def drop_page_cache(path: Path) -> None:
    """Ask the kernel to release this file's cached pages (shared host, keep RAM free)."""
    if not hasattr(os, "posix_fadvise"):
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def save_tensors(obj: Any, path: Path) -> None:
    """torch.save, then flush to disk and drop the page cache for the written file."""
    import torch

    with path.open("wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    drop_page_cache(path)


def load_tensors(path: Path) -> Any:
    """torch.load onto CPU, then drop the page cache for the file that was read."""
    import torch

    try:
        return torch.load(path, map_location="cpu")
    finally:
        drop_page_cache(path)


def _message_to_dict(message: Message) -> dict[str, Any]:
    return {
        "role": message.role,
        "content": message.content,
        "turn_id": message.turn_id,
        "has_answer": message.has_answer,
    }


def _session_to_dict(session: Session) -> dict[str, Any]:
    return {
        "session_id": session.session_id,
        "date": session.date,
        "messages": [_message_to_dict(message) for message in session.messages],
    }


def _message_from_dict(raw: dict[str, Any]) -> Message:
    return Message(
        role=raw["role"],
        content=str(raw["content"]),
        turn_id=raw.get("turn_id"),
        has_answer=bool(raw.get("has_answer", False)),
    )


def _session_from_dict(raw: dict[str, Any]) -> Session:
    return Session(
        session_id=str(raw["session_id"]),
        date=str(raw.get("date", "")),
        messages=[_message_from_dict(message) for message in raw.get("messages", [])],
    )


def question_to_dict(question: Question) -> dict[str, Any]:
    return {
        "question_id": question.question_id,
        "source": question.source,
        "question": question.question,
        "current_answer": question.current_answer,
        "stale_answer": question.stale_answer,
        "system_prompt": question.system_prompt,
        "question_date": question.question_date,
        "candidate_frame": question.candidate_frame,
        "candidates": question.candidates,
        "old_sessions": [_session_to_dict(session) for session in question.old_sessions],
        "new_sessions": [_session_to_dict(session) for session in question.new_sessions],
        "distractor_sessions": [_session_to_dict(session) for session in question.distractor_sessions],
        "notes": question.notes,
    }


def question_from_dict(raw: dict[str, Any]) -> Question:
    return Question(
        question_id=str(raw["question_id"]),
        source=str(raw["source"]),
        question=str(raw["question"]),
        current_answer=str(raw["current_answer"]),
        stale_answer=str(raw["stale_answer"]) if raw.get("stale_answer") else None,
        system_prompt=str(raw["system_prompt"]),
        question_date=str(raw["question_date"]) if raw.get("question_date") else None,
        candidate_frame=str(raw["candidate_frame"]) if raw.get("candidate_frame") else None,
        candidates=[str(value) for value in raw.get("candidates", [])],
        old_sessions=[_session_from_dict(value) for value in raw.get("old_sessions", [])],
        new_sessions=[_session_from_dict(value) for value in raw.get("new_sessions", [])],
        distractor_sessions=[_session_from_dict(value) for value in raw.get("distractor_sessions", [])],
        notes=dict(raw.get("notes", {})),
    )


def write_questions(path: Path, questions: list[Question]) -> None:
    write_jsonl(path, (question_to_dict(question) for question in questions))


def read_questions(path: Path) -> list[Question]:
    return [question_from_dict(row) for row in read_jsonl(path)]
