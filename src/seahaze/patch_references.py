from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from seahaze.prompts import patch_repeat_reference
from seahaze.rules import rule_demo_messages
from seahaze.schema import Message, PatchReference, Question, Session
from seahaze.scoring import generate_texts_shared_prefix
from seahaze.text import jaccard

SELF_STUDY_PROMPTS = (
    "Summarize the main points of the context.",
    "Aggregate all the key facts mentioned in the context.",
    (
        "Structure the information in JSON form and include all important details "
        "like dates, times, names, and numerical values."
    ),
)


def session_references(
    model,
    tokenizer,
    session: Session,
    *,
    system_prompt: str = "You are a helpful assistant.",
    include_self_study: bool = True,
    rule_question: Question | None = None,
    include_rule_demo: bool = False,
) -> list[PatchReference]:
    teacher, student, suffix = patch_repeat_reference(session)
    teacher[0] = Message("system", system_prompt)
    student[0] = Message("system", system_prompt)
    references = [PatchReference(teacher, student, suffix, "repeat")]
    generated_requests: list[tuple[list[Message], list[Message], str, int]] = []
    if include_self_study:
        history = [Message(message.role, message.content) for message in session.messages if message.role != "system"]
        for prompt in SELF_STUDY_PROMPTS:
            request = Message("user", prompt)
            teacher_messages = [Message("system", system_prompt), *history, request]
            student_messages = [Message("system", system_prompt), request]
            generated_requests.append(
                (
                    teacher_messages,
                    student_messages,
                    f"self_study:{prompt[:32]}",
                    512,
                )
            )
    if include_rule_demo and rule_question is not None:
        teacher_messages, student_messages = rule_demo_messages(rule_question, session)
        generated_requests.append((teacher_messages, student_messages, "rule_demo", 400))
    if generated_requests:
        answers = generate_texts_shared_prefix(
            model,
            tokenizer,
            [request[0] for request in generated_requests],
            max_new_tokens=[request[3] for request in generated_requests],
            temperature=0.0,
        )
        references.extend(
            PatchReference(
                teacher_messages,
                student_messages,
                answer,
                kind,
            )
            for (teacher_messages, student_messages, kind, _), answer in zip(
                generated_requests,
                answers,
                strict=True,
            )
            if answer
        )
    return references


def references_for_sessions(
    model,
    tokenizer,
    sessions: Sequence[Session],
    *,
    system_prompt: str,
    eval_question: str,
    include_self_study: bool = True,
    max_jaccard: float = 0.5,
    rule_question: Question | None = None,
    include_rule_demo: bool = False,
    cache_path: Path | None = None,
    reuse_cache_path: Path | None = None,
) -> tuple[list[PatchReference], int]:
    if cache_path is not None and cache_path.exists():
        references = load_references(cache_path)
        return references, 0
    if reuse_cache_path is not None and reuse_cache_path.exists():
        references = load_references(reuse_cache_path)
        if not include_rule_demo:
            references = [reference for reference in references if reference.kind != "rule_demo"]
        elif not any(reference.kind == "rule_demo" for reference in references):
            raise ValueError(f"Reusable cache does not contain rule demonstrations: {reuse_cache_path}")
        if cache_path is not None:
            save_references(cache_path, references)
        return references, 0
    references: list[PatchReference] = []
    removed = 0
    for session in sessions:
        for reference in session_references(
            model,
            tokenizer,
            session,
            system_prompt=system_prompt,
            include_self_study=include_self_study,
            rule_question=rule_question,
            include_rule_demo=include_rule_demo,
        ):
            if jaccard(reference.suffix_text, eval_question) >= max_jaccard:
                removed += 1
                continue
            references.append(reference)
    if cache_path is not None:
        save_references(cache_path, references)
    return references, removed


def save_references(path: Path, references: Sequence[PatchReference]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for reference in references:
            handle.write(
                json.dumps(
                    {
                        "kind": reference.kind,
                        "suffix_text": reference.suffix_text,
                        "teacher_messages": [
                            {
                                "role": message.role,
                                "content": message.content,
                                "turn_id": message.turn_id,
                                "has_answer": message.has_answer,
                            }
                            for message in reference.teacher_messages
                        ],
                        "student_messages": [
                            {
                                "role": message.role,
                                "content": message.content,
                                "turn_id": message.turn_id,
                                "has_answer": message.has_answer,
                            }
                            for message in reference.student_messages
                        ],
                    },
                    ensure_ascii=True,
                )
            )
            handle.write("\n")


def load_references(path: Path) -> list[PatchReference]:
    references = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            references.append(
                PatchReference(
                    teacher_messages=[
                        Message(
                            role=item["role"],
                            content=item["content"],
                            turn_id=item.get("turn_id"),
                            has_answer=bool(item.get("has_answer", False)),
                        )
                        for item in raw["teacher_messages"]
                    ],
                    student_messages=[
                        Message(
                            role=item["role"],
                            content=item["content"],
                            turn_id=item.get("turn_id"),
                            has_answer=bool(item.get("has_answer", False)),
                        )
                        for item in raw["student_messages"]
                    ],
                    suffix_text=raw["suffix_text"],
                    kind=raw["kind"],
                )
            )
    return references


def leak_check(question: Question, references: Sequence[PatchReference]) -> dict[str, int]:
    removed = sum(int(jaccard(reference.suffix_text, question.question) >= 0.5) for reference in references)
    return {"references": len(references), "leaking": removed}
