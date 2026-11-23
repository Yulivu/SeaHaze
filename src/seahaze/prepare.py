from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from seahaze.constants import (
    SOURCE_LONGMEM_DISTRACTOR,
    SOURCE_LONGMEM_ORACLE,
    SOURCE_MAB,
    SOURCE_PIPPA,
    SOURCE_RULES,
)
from seahaze.data import (
    build_longmemeval_questions,
    load_mab_records,
    mab_sessions,
    pippa_change_points,
    select_pippa_records,
    shortest_single_hop_mab,
)
from seahaze.extraction import (
    extract_mab_stale,
    extract_pippa_state,
    extract_stale_longmemeval,
    pippa_questions_from_extractions,
)
from seahaze.prompts import pippa_persona
from seahaze.rules import prepare_ritual_questions
from seahaze.schema import Message, Question


@dataclass
class PreparationReport:
    source: str
    input_count: int
    retained_count: int
    rejected_count: int
    details: dict[str, object]


def _token_counter(tokenizer):
    return lambda text: len(tokenizer(text, add_special_tokens=False).input_ids)


def prepare_longmemeval(
    model,
    tokenizer,
    *,
    oracle_path: Path,
    s_path: Path,
) -> tuple[list[Question], list[PreparationReport]]:
    questions = build_longmemeval_questions(
        oracle_path,
        s_path,
        token_count=_token_counter(tokenizer),
    )
    retained: list[Question] = []
    reasons: dict[str, int] = {}
    per_source = {SOURCE_LONGMEM_ORACLE: 0, SOURCE_LONGMEM_DISTRACTOR: 0}
    for question in questions:
        stale, detail = extract_stale_longmemeval(model, tokenizer, question)
        question.stale_answer = stale
        question.notes["stale_extraction"] = detail
        if stale:
            retained.append(question)
            per_source[question.source] += 1
        else:
            reason = str(detail.get("reason", "unknown"))
            reasons[reason] = reasons.get(reason, 0) + 1
    reports = []
    for source in (SOURCE_LONGMEM_ORACLE, SOURCE_LONGMEM_DISTRACTOR):
        source_questions = [question for question in questions if question.source == source]
        source_retained = [question for question in retained if question.source == source]
        reports.append(
            PreparationReport(
                source,
                len(source_questions),
                len(source_retained),
                len(source_questions) - len(source_retained),
                {"per_source": per_source, "rejections": reasons},
            )
        )
    return retained, reports


def prepare_pippa(
    model,
    tokenizer,
    *,
    path: Path,
    limit: int = 100,
) -> tuple[list[Question], list[PreparationReport]]:
    records = select_pippa_records(path, _token_counter(tokenizer), limit=limit)
    rng = random.Random(20261122)
    questions: list[Question] = []
    skipped = {"no_change": 0, "invalid_extraction": 0}
    for record_index, record in enumerate(records):
        turns = record.get("conversation", [])
        messages: list[Message] = []
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            role = "user" if bool(turn.get("is_human")) else "assistant"
            messages.append(Message(role, str(turn.get("message", "")).replace("{{user}}", "User")))
        change_indexes = pippa_change_points(messages, rng=rng)
        if not change_indexes:
            skipped["no_change"] += 1
            continue
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        persona_ids = tokenizer(persona, add_special_tokens=False).input_ids[:1024]
        persona = tokenizer.decode(persona_ids, skip_special_tokens=True)
        extractions = []
        for change_index in change_indexes:
            extraction = extract_pippa_state(
                model,
                tokenizer,
                bot_name=str(record.get("bot_name", "Assistant")),
                turns=messages,
                change_index=change_index,
            )
            if extraction is None:
                skipped["invalid_extraction"] += 1
            else:
                extractions.append(extraction)
        questions.extend(
            pippa_questions_from_extractions(
                persona=persona,
                turns=messages,
                extractions=extractions,
                anonymous_prefix=f"pippa-{record_index:04d}",
                source_index=int(record.get("_selection_index", record_index)),
            )
        )
    report = PreparationReport(
        SOURCE_PIPPA,
        len(records),
        len(questions),
        len(records) - len(questions),
        {
            "skipped": skipped,
            "selected_source_indices": sorted(int(record["_selection_index"]) for record in records),
        },
    )
    return questions, [report]


def prepare_mab(
    model,
    tokenizer,
    *,
    path: Path,
) -> tuple[list[Question], list[PreparationReport]]:
    records = shortest_single_hop_mab(load_mab_records(path), _token_counter(tokenizer))
    questions: list[Question] = []
    reasons: dict[str, int] = {}
    for record in records:
        change_index, stale, detail = extract_mab_stale(
            model,
            tokenizer,
            context=record.context,
            question=record.question,
            current_answer=record.current_answer,
        )
        if change_index is None or stale is None:
            reason = str(detail.get("reason", "unknown"))
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        lines = record.context.splitlines()
        old_text = "\n".join(lines[:change_index])
        new_text = "\n".join(lines[change_index:])
        questions.append(
            Question(
                question_id=f"mab-{record.source_id}",
                source=SOURCE_MAB,
                question=record.question,
                current_answer=record.current_answer,
                stale_answer=stale,
                system_prompt="You are a helpful assistant.",
                old_sessions=mab_sessions(old_text),
                new_sessions=mab_sessions(new_text),
                notes={"question_type": record.question_type, "change_line": change_index},
            )
        )
    report = PreparationReport(
        SOURCE_MAB,
        len(records),
        len(questions),
        len(records) - len(questions),
        {"rejections": reasons},
    )
    return questions, [report]


def prepare_rules(
    tokenizer,
    *,
    pippa_path: Path,
    phrase_path: Path,
) -> tuple[list[Question], list[PreparationReport]]:
    questions, details = prepare_ritual_questions(
        tokenizer,
        pippa_path=pippa_path,
        phrase_path=phrase_path,
    )
    return questions, [
        PreparationReport(
            SOURCE_RULES,
            len(details["selected_source_indices"]),
            len(questions),
            len(details["selected_source_indices"]) - len(questions),
            details,
        )
    ]
