from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence

from seahaze.constants import SOURCE_PIPPA
from seahaze.data import classify_time
from seahaze.schema import Message, Question, Session
from seahaze.scoring import generate_text
from seahaze.text import answers_distinct, normalize_answer

STALE_ANSWER_PROMPT = """Below are excerpts from earlier conversations between a user and an assistant.

{excerpts}

Question: {question}
Based ONLY on these excerpts, what would the answer to this question have been at that time?
Reply with a short phrase copied exactly from the excerpts, or NONE if the excerpts do not answer it."""

PIPPA_EXTRACTION_PROMPT = """Here is part of a role-play conversation.

{messages}

Answer in JSON with four keys:
"location_before": where the characters are before the marked message,
"location_after": where they are after it,
"time_before": the time of day before it,
"time_after": the time of day after it.
Each value must be a short phrase copied exactly from the conversation, or null.
The marked message is the 4th one."""


def evidence_excerpts(sessions: Sequence[Session]) -> str:
    excerpts: list[str] = []
    for session in sessions:
        indexes = [index for index, message in enumerate(session.messages) if message.has_answer]
        selected: set[int] = set()
        for index in indexes:
            selected.update(range(max(0, index - 1), min(len(session.messages), index + 2)))
        for index in sorted(selected):
            message = session.messages[index]
            excerpts.append(f"{message.role}: {message.content}")
    return "\n".join(excerpts)


def extract_stale_longmemeval(
    model,
    tokenizer,
    question: Question,
) -> tuple[str | None, dict[str, object]]:
    excerpts = evidence_excerpts(question.old_sessions)
    if not excerpts.strip():
        return None, {"reason": "no_has_answer_excerpts"}
    prompt = STALE_ANSWER_PROMPT.format(excerpts=excerpts, question=question.question)
    stale = generate_text(
        model,
        tokenizer,
        [Message("user", prompt)],
        max_new_tokens=48,
        temperature=0.0,
    )
    stale = stale.strip().strip("\"'")
    normalized = normalize_answer(stale)
    found = bool(normalized and normalized in normalize_answer(excerpts))
    distinct = found and answers_distinct(question.current_answer, stale)
    reason = "ok" if distinct else ("not_in_excerpts" if not found else "not_distinct")
    return (stale if distinct else None), {
        "reason": reason,
        "normalized_in_excerpts": found,
        "distinct": distinct,
    }


def _json_object(text: str) -> dict[str, object] | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _appears_in(text: str, phrase: str) -> bool:
    normalized_phrase = normalize_answer(phrase)
    return bool(normalized_phrase and normalized_phrase in normalize_answer(text))


def extract_pippa_state(
    model,
    tokenizer,
    *,
    bot_name: str,
    turns: Sequence[Message],
    change_index: int,
) -> dict[str, object] | None:
    start = max(0, change_index - 3)
    stop = min(len(turns), change_index + 4)
    window = list(turns[start:stop])
    marked_index = change_index - start
    rendered = "\n".join(f"{'User' if message.role == 'user' else bot_name}: {message.content}" for message in window)
    response = generate_text(
        model,
        tokenizer,
        [Message("user", PIPPA_EXTRACTION_PROMPT.format(messages=rendered))],
        max_new_tokens=160,
        temperature=0.0,
    )
    data = _json_object(response)
    if data is None:
        return None
    before_text = "\n".join(message.content for message in turns[:change_index])
    after_text = "\n".join(message.content for message in turns[change_index:])
    result = {
        "change_index": change_index,
        "marked_index_in_window": marked_index,
        "location_before": data.get("location_before"),
        "location_after": data.get("location_after"),
        "time_before": data.get("time_before"),
        "time_after": data.get("time_after"),
    }
    for key in ("location_before", "location_after"):
        value = result[key]
        if not isinstance(value, str) or not _appears_in(before_text if key.endswith("before") else after_text, value):
            return None
    if not answers_distinct(str(result["location_before"]), str(result["location_after"])):
        return None
    time_before = classify_time(str(result["time_before"] or ""))
    time_after = classify_time(str(result["time_after"] or ""))
    result["time_before_class"] = time_before
    result["time_after_class"] = time_after
    if time_before is None or time_after is None or time_before == time_after:
        result["time_valid"] = False
    else:
        result["time_valid"] = True
    return result


def extract_mab_stale(
    model,
    tokenizer,
    *,
    context: str,
    question: str,
    current_answer: str,
) -> tuple[int | None, str | None, dict[str, object]]:
    prompt = f"""Read the facts and identify the single earlier fact that is overturned
by a later fact for this question.

Question: {question}
Current answer: {current_answer}

Facts:
{context}

Return JSON only with:
"change_sentence": the later sentence that introduces the change, copied exactly,
"old_answer": the short earlier answer, copied exactly.
If no single earlier answer is overturned, return null for both."""
    response = generate_text(
        model,
        tokenizer,
        [Message("user", prompt)],
        max_new_tokens=128,
        temperature=0.0,
    )
    data = _json_object(response)
    if data is None:
        return None, None, {"reason": "invalid_json"}
    change = data.get("change_sentence")
    old = data.get("old_answer")
    if not isinstance(change, str) or not isinstance(old, str):
        return None, None, {"reason": "missing_fields"}
    normalized_change = normalize_answer(change)
    normalized_old = normalize_answer(old)
    if not normalized_change or normalized_change not in normalize_answer(context):
        return None, None, {"reason": "change_not_in_context"}
    if not normalized_old or normalized_old not in normalize_answer(context):
        return None, None, {"reason": "old_answer_not_in_context"}
    if not answers_distinct(current_answer, old):
        return None, None, {"reason": "answers_not_distinct"}
    lines = context.splitlines()
    change_index: int | None = None
    for index, line in enumerate(lines):
        if normalized_change in normalize_answer(line):
            change_index = index
            break
    if change_index is None:
        return None, None, {"reason": "change_line_not_found"}
    return change_index, old, {"reason": "ok"}


def pippa_questions_from_extractions(
    *,
    persona: str,
    turns: Sequence[Message],
    extractions: Sequence[dict[str, object]],
    anonymous_prefix: str,
    source_index: int | None = None,
) -> list[Question]:
    questions: list[Question] = []
    for index, extraction in enumerate(extractions):
        change_index = int(extraction["change_index"])
        old = [Session("old", "", list(turns[:change_index]))]
        new = [Session("new", "", list(turns[change_index : change_index + 8]))]
        questions.append(
            Question(
                question_id=f"{anonymous_prefix}-loc-{index}",
                source=SOURCE_PIPPA,
                question="(OOC: in a few words, where are we right now?)",
                current_answer=str(extraction["location_after"]),
                stale_answer=str(extraction["location_before"]),
                system_prompt=persona,
                old_sessions=old,
                new_sessions=new,
                candidate_frame="(OOC: We are at {c}.)",
                notes={"kind": "location", "selection_index": source_index},
            )
        )
        if extraction.get("time_valid"):
            before = str(extraction["time_before_class"])
            after = str(extraction["time_after_class"])
            questions.append(
                Question(
                    question_id=f"{anonymous_prefix}-time-{index}",
                    source=SOURCE_PIPPA,
                    question=("(OOC: what time of day is it right now: morning, afternoon, evening or night?)"),
                    current_answer=after,
                    stale_answer=before,
                    system_prompt=persona,
                    old_sessions=old,
                    new_sessions=new,
                    candidate_frame="(OOC: It is {c}.)",
                    candidates=["morning", "afternoon", "evening", "night"],
                    notes={"kind": "time", "selection_index": source_index},
                )
            )
    return questions


def sample_answer_pairs(
    questions: Sequence[Question],
    *,
    limit: int = 20,
    seed: int = 20261122,
) -> list[dict[str, str]]:
    eligible = [question for question in questions if question.stale_answer and question.current_answer]
    rng = random.Random(seed)
    chosen = eligible if len(eligible) <= limit else rng.sample(eligible, limit)
    return [
        {
            "question_id": question.question_id,
            "stale": question.stale_answer or "",
            "current": question.current_answer,
        }
        for question in chosen
    ]
