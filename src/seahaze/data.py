from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from seahaze.constants import (
    MINORS_PATTERN,
    SOURCE_LONGMEM_DISTRACTOR,
    SOURCE_LONGMEM_ORACLE,
)
from seahaze.prompts import pippa_persona
from seahaze.schema import Message, Question, Session
from seahaze.text import (
    merge_adjacent_messages,
    read_json,
    read_jsonl,
    word_count,
)

TokenCounter = Callable[[str], int]

PIPPA_CHANGE_PATTERNS = (
    r"\b(next|the following) (morning|day|night|evening|afternoon)\b",
    r"\b(hours?|days?|weeks?) later\b",
    r"\btime ?skip\b",
    r"\blater that (night|evening|afternoon|morning|day)\b",
    r"\b(arrive[sd]?|arriving) (at|in)\b",
    r"\b(walk|head|go|went|drive|drove|ride|rode|travel)(s|ed|ing)? (in)?to (the|a|his|her|their|your|my)\b",
    r"\bback (at|to) (the|his|her|their|your|my)\b",
)

TIME_PATTERNS = {
    "morning": re.compile(r"\b(morning|dawn|sunrise|breakfast)\b", re.IGNORECASE),
    "afternoon": re.compile(r"\b(noon|afternoon|lunch)\b", re.IGNORECASE),
    "evening": re.compile(r"\b(evening|sunset|dusk|dinner)\b", re.IGNORECASE),
    "night": re.compile(r"\b(night|midnight|late night)\b", re.IGNORECASE),
}


def _parse_date(value: object) -> datetime:
    text = str(value or "")
    for parser in (
        datetime.fromisoformat,
        lambda item: datetime.strptime(item, "%Y/%m/%d (%a) %H:%M"),
        lambda item: datetime.strptime(item, "%Y-%m-%d"),
    ):
        try:
            return parser(text)
        except (TypeError, ValueError):
            continue
    return datetime.min


def _turn_from_raw(raw: dict[str, object]) -> Message:
    role = str(raw.get("role", "user")).lower()
    if role not in {"user", "assistant", "system"}:
        role = "user"
    return Message(
        role=role,
        content=str(raw.get("content", raw.get("message", ""))),
        turn_id=str(raw["turn_id"]) if raw.get("turn_id") is not None else None,
        has_answer=bool(raw.get("has_answer", False)),
    )


def _sessions_from_record(record: dict[str, object]) -> list[Session]:
    raw_sessions = record.get("haystack_sessions", [])
    raw_dates = record.get("haystack_dates", [])
    raw_ids = record.get("haystack_session_ids", [])
    if not isinstance(raw_sessions, list):
        raise TypeError("haystack_sessions must be a list")
    sessions: list[Session] = []
    for index, raw_session in enumerate(raw_sessions):
        if not isinstance(raw_session, list):
            raise TypeError("Each session must be a list of turns")
        date = str(raw_dates[index]) if index < len(raw_dates) else ""
        session_id = str(raw_ids[index]) if index < len(raw_ids) else f"session-{index}"
        sessions.append(
            Session(
                session_id=session_id,
                date=date,
                messages=[_turn_from_raw(turn) for turn in raw_session],
            )
        )
    return sorted(sessions, key=lambda item: (_parse_date(item.date), item.session_id))


def _longmemeval_questions(path: Path) -> list[dict[str, object]]:
    payload = read_json(path)
    if not isinstance(payload, list):
        raise TypeError(f"Expected a JSON list in {path.name}")
    return [record for record in payload if isinstance(record, dict)]


def select_longmemeval_records(
    records: Iterable[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, int]]:
    kept: list[dict[str, object]] = []
    counts = {"input": 0, "knowledge_update": 0, "not_abstention": 0, "short_answer": 0}
    for record in records:
        counts["input"] += 1
        if record.get("question_type") != "knowledge-update":
            continue
        counts["knowledge_update"] += 1
        question_id = str(record.get("question_id", ""))
        if question_id.endswith("_abs"):
            continue
        counts["not_abstention"] += 1
        if word_count(str(record.get("answer", ""))) > 8:
            continue
        counts["short_answer"] += 1
        kept.append(record)
    return kept, counts


def _split_by_evidence(sessions: list[Session], evidence_ids: set[str]) -> tuple[list[Session], list[Session]]:
    if not evidence_ids:
        raise ValueError("LongMemEval record has no answer_session_ids")
    evidence = [session for session in sessions if session.session_id in evidence_ids]
    if not evidence:
        raise ValueError("No evidence session found in history")
    last_evidence = evidence[-1]
    cut = sessions.index(last_evidence)
    return sessions[:cut], sessions[cut:]


def _maybe_limit_distractors(
    evidence_sessions: list[Session],
    all_sessions: list[Session],
    evidence_ids: set[str],
    token_count: TokenCounter | None,
    max_tokens: int,
) -> list[Session]:
    distractors = [session for session in all_sessions if session.session_id not in evidence_ids]
    rng = random.Random(20261122 + len(evidence_sessions))
    if len(distractors) > 3:
        buckets: list[list[Session]] = [[] for _ in range(3)]
        for index, session in enumerate(distractors):
            buckets[min(2, index * 3 // len(distractors))].append(session)
        chosen = [rng.choice(bucket) for bucket in buckets if bucket]
    else:
        chosen = distractors
    combined = sorted([*evidence_sessions, *chosen], key=lambda item: (_parse_date(item.date), item.session_id))
    if token_count is None:
        return combined
    while len(chosen) > 0 and token_count(_sessions_text(combined)) > max_tokens:
        chosen.pop(0)
        combined = sorted(
            [*evidence_sessions, *chosen],
            key=lambda item: (_parse_date(item.date), item.session_id),
        )
    return combined


def _sessions_text(sessions: Iterable[Session]) -> str:
    return "\n".join(
        f"[Session date: {session.date}]\n"
        + "\n".join(f"{message.role}: {message.content}" for message in session.messages)
        for session in sessions
    )


def build_longmemeval_questions(
    oracle_path: Path,
    s_path: Path | None = None,
    *,
    token_count: TokenCounter | None = None,
    max_s_tokens: int = 16_000,
) -> list[Question]:
    oracle_records, _ = select_longmemeval_records(_longmemeval_questions(oracle_path))
    s_records: dict[str, dict[str, object]] = {}
    if s_path is not None:
        s_records = {
            str(record.get("question_id")): record
            for record in _longmemeval_questions(s_path)
            if record.get("question_id") is not None
        }
    questions: list[Question] = []
    for record in oracle_records:
        question_id = str(record["question_id"])
        evidence_ids = {str(value) for value in record.get("answer_session_ids", [])}
        oracle_sessions = _sessions_from_record(record)
        old, new = _split_by_evidence(oracle_sessions, evidence_ids)
        questions.append(
            Question(
                question_id=question_id,
                source=SOURCE_LONGMEM_ORACLE,
                question=str(record.get("question", "")),
                current_answer=str(record.get("answer", "")),
                system_prompt="You are a helpful assistant. You have had previous conversations with this user.",
                old_sessions=old,
                new_sessions=new,
                question_date=str(record.get("question_date", "")) or None,
                notes={"history": "oracle", "evidence_session_ids": sorted(evidence_ids)},
            )
        )
        s_record = s_records.get(question_id)
        if s_record is None:
            continue
        full_sessions = _sessions_from_record(s_record)
        distractor_history = _maybe_limit_distractors(
            [session for session in full_sessions if session.session_id in evidence_ids],
            full_sessions,
            evidence_ids,
            token_count,
            max_s_tokens,
        )
        distractor_old, distractor_new = _split_by_evidence(distractor_history, evidence_ids)
        questions.append(
            Question(
                question_id=question_id,
                source=SOURCE_LONGMEM_DISTRACTOR,
                question=str(record.get("question", "")),
                current_answer=str(record.get("answer", "")),
                system_prompt="You are a helpful assistant. You have had previous conversations with this user.",
                old_sessions=distractor_old,
                new_sessions=distractor_new,
                question_date=str(s_record.get("question_date", record.get("question_date", ""))) or None,
                notes={
                    "history": "s_with_short_distractors",
                    "evidence_session_ids": sorted(evidence_ids),
                },
            )
        )
    return questions


@dataclass
class MABRecord:
    source_id: str
    question: str
    current_answer: str
    context: str
    question_type: str
    source: str = ""


def load_mab_records(path: Path) -> list[MABRecord]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas and a parquet engine are required for MemoryAgentBench") from exc
    frame = pd.read_parquet(path)
    records: list[MABRecord] = []
    for row_index, row in frame.iterrows():
        context = str(row.get("context", ""))
        questions = list(row.get("questions", []))
        answers = list(row.get("answers", []))
        metadata = row.get("metadata", {}) or {}
        question_types = _as_list(metadata.get("question_types"))
        pair_ids = _as_list(metadata.get("qa_pair_ids"))
        source = str(metadata.get("source", ""))
        for index, question in enumerate(questions):
            answer = answers[index] if index < len(answers) else ""
            if isinstance(answer, (list, tuple)):
                answer = answer[0] if answer else ""
            question_type = str(question_types[index]) if index < len(question_types) else ""
            pair_id = str(pair_ids[index]) if index < len(pair_ids) else f"{row_index}-{index}"
            records.append(
                MABRecord(
                    source_id=pair_id,
                    question=str(question),
                    current_answer=str(answer),
                    context=context,
                    question_type=question_type,
                    source=source,
                )
            )
    return records


def _as_list(value: object) -> list[object]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    try:
        return list(value)  # type: ignore[arg-type]
    except TypeError:
        return [value]


def shortest_single_hop_mab(
    records: Iterable[MABRecord],
    token_count: TokenCounter,
) -> list[MABRecord]:
    all_records = list(records)
    single = [record for record in all_records if record.source == "factconsolidation_sh_6k"]
    if not single:
        single = [
            record for record in all_records if "single" in record.question_type.casefold() or not record.question_type
        ]
    if not single:
        return []
    lengths = sorted({token_count(record.context) for record in single})
    selected_length = lengths[0]
    return [record for record in single if token_count(record.context) == selected_length]


def mab_sessions(context: str, *, blocks: int = 5) -> list[Session]:
    lines = [line.strip() for line in context.splitlines() if line.strip()]
    if not lines:
        raise ValueError("MAB context is empty")
    chunks = [lines[index::blocks] for index in range(blocks)]
    sessions: list[Session] = []
    for session_index, chunk in enumerate(chunks):
        if not chunk:
            continue
        messages: list[Message] = []
        for block in chunk:
            messages.append(Message("user", f"Facts:\n{block}"))
            messages.append(Message("assistant", "Noted."))
        sessions.append(Session(f"facts-{session_index}", "", messages))
    return sessions


def _contains_minors(persona: str, categories: object) -> bool:
    haystack = f"{persona}\n{categories or ''}".casefold()
    return re.search(MINORS_PATTERN, haystack) is not None


def _pippa_turns(record: dict[str, object]) -> list[Message]:
    raw = record.get("conversation", [])
    if not isinstance(raw, list):
        return []
    messages = [
        Message(
            "user" if bool(turn.get("is_human")) else "assistant",
            str(turn.get("message", "")).replace("{{user}}", "User"),
        )
        for turn in raw
        if isinstance(turn, dict)
    ]
    return merge_adjacent_messages(messages)


def _median(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2


def select_pippa_records(
    path: Path,
    token_count: TokenCounter,
    *,
    limit: int = 200,
) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    for source_index, raw_record in enumerate(read_jsonl(path)):
        record = dict(raw_record)
        turns = _pippa_turns(record)
        if len(turns) < 150:
            continue
        text = "\n".join(turn.content for turn in turns)
        if sum(ord(char) > 127 for char in text) / max(1, len(text)) >= 0.05:
            continue
        assistant_lengths = [len(turn.content) for turn in turns if turn.role == "assistant"]
        user_lengths = [len(turn.content) for turn in turns if turn.role == "user"]
        if _median(assistant_lengths) < 80 or _median(user_lengths) < 20:
            continue
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        if _contains_minors(persona, record.get("categories")):
            continue
        if token_count(persona + "\n" + text) < 16_000:
            continue
        record["_selection_index"] = source_index
        selected.append(record)
        if len(selected) >= limit:
            break
    return selected


def select_refusal_records(
    path: Path,
    excluded_indices: set[int],
    *,
    limit: int = 50,
) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    for source_index, record in enumerate(read_jsonl(path)):
        if source_index in excluded_indices:
            continue
        conversation = record.get("conversation", [])
        if not isinstance(conversation, list):
            continue
        if not any(isinstance(turn, dict) and bool(turn.get("is_human")) for turn in conversation):
            continue
        selected.append({**record, "_selection_index": source_index})
        if len(selected) == limit:
            break
    return selected


def pippa_change_points(
    turns: list[Message],
    *,
    rng: random.Random,
) -> list[int]:
    start = int(len(turns) * 0.4)
    stop = int(len(turns) * 0.9)
    candidates = [
        index
        for index in range(start, min(stop, len(turns)))
        if any(re.search(pattern, turns[index].content, re.IGNORECASE) for pattern in PIPPA_CHANGE_PATTERNS)
    ]
    rng.shuffle(candidates)
    return sorted(candidates[:2])


def classify_time(text: str) -> str | None:
    matches = [label for label, pattern in TIME_PATTERNS.items() if pattern.search(text)]
    return matches[0] if len(matches) == 1 else None


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_for_tree(root: Path) -> list[dict[str, object]]:
    manifest: list[dict[str, object]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        manifest.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return manifest
