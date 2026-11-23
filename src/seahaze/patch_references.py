from __future__ import annotations

from collections.abc import Sequence

from seahaze.prompts import patch_repeat_reference
from seahaze.rules import rule_demo_reference
from seahaze.schema import Message, PatchReference, Question, Session
from seahaze.scoring import generate_text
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
) -> list[PatchReference]:
    teacher, student, suffix = patch_repeat_reference(session)
    teacher[0] = Message("system", system_prompt)
    student[0] = Message("system", system_prompt)
    references = [PatchReference(teacher, student, suffix, "repeat")]
    if include_self_study:
        history = [Message(message.role, message.content) for message in session.messages if message.role != "system"]
        for prompt in SELF_STUDY_PROMPTS:
            request = Message("user", prompt)
            teacher_messages = [Message("system", system_prompt), *history, request]
            student_messages = [Message("system", system_prompt), request]
            answer = generate_text(
                model,
                tokenizer,
                teacher_messages,
                max_new_tokens=512,
                temperature=0.0,
            )
            if answer:
                references.append(
                    PatchReference(
                        teacher_messages,
                        student_messages,
                        answer,
                        f"self_study:{prompt[:32]}",
                    )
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
) -> tuple[list[PatchReference], int]:
    references: list[PatchReference] = []
    removed = 0
    for session in sessions:
        for reference in session_references(
            model,
            tokenizer,
            session,
            system_prompt=system_prompt,
            include_self_study=include_self_study,
        ):
            if jaccard(reference.suffix_text, eval_question) >= max_jaccard:
                removed += 1
                continue
            references.append(reference)
        if include_rule_demo and rule_question is not None:
            demo = rule_demo_reference(model, tokenizer, rule_question, session)
            if demo is not None:
                if jaccard(demo.suffix_text, eval_question) >= max_jaccard:
                    removed += 1
                else:
                    references.append(demo)
    return references, removed


def leak_check(question: Question, references: Sequence[PatchReference]) -> dict[str, int]:
    removed = sum(int(jaccard(reference.suffix_text, question.question) >= 0.5) for reference in references)
    return {"references": len(references), "leaking": removed}
