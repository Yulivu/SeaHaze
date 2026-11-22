from __future__ import annotations

from collections.abc import Sequence

from seahaze.constants import SYSTEM_PLAIN, SYSTEM_WITH_HISTORY
from seahaze.schema import Message, Session


def longmemeval_history_messages(sessions: Sequence[Session]) -> list[Message]:
    messages = [Message("system", SYSTEM_WITH_HISTORY)]
    for session in sessions:
        for index, turn in enumerate(session.messages):
            content = turn.content
            if turn.role == "user" and index == 0:
                content = f"[Session date: {session.date}] {content}"
            messages.append(Message(turn.role, content, turn.turn_id, turn.has_answer))
    return messages


def longmemeval_question_message(question: str, question_date: str | None) -> Message:
    date_prefix = f"[Current date: {question_date}] " if question_date else ""
    return Message("user", f"{date_prefix}{question} Answer with a short phrase.")


def mab_messages(facts: Sequence[str], question: str) -> list[Message]:
    messages = [Message("system", SYSTEM_PLAIN)]
    for block in facts:
        messages.append(Message("user", f"Facts:\n{block}"))
        messages.append(Message("assistant", "Noted."))
    messages.append(Message("user", f"{question} Answer with a short phrase."))
    return messages


def pippa_persona(bot_name: str, description: str, definitions: str) -> str:
    text = f"You are {bot_name}. {description}\n{definitions}"
    return text.replace("{{char}}", bot_name).replace("{{user}}", "User")


def pippa_messages(persona: str, turns: Sequence[Message]) -> list[Message]:
    return [Message("system", persona), *turns]


def patch_repeat_reference(session: Session) -> tuple[list[Message], list[Message], str]:
    raw = "\n".join(
        f"{'User' if message.role == 'user' else 'Assistant'}: {message.content}"
        for message in session.messages
        if message.role != "system"
    )
    history = [
        Message(message.role, message.content, message.turn_id, message.has_answer)
        for message in session.messages
        if message.role != "system"
    ]
    request = Message("user", "Repeat the conversation extract verbatim.")
    teacher = [Message("system", SYSTEM_PLAIN), *history, request]
    student = [Message("system", SYSTEM_PLAIN), request]
    return teacher, student, raw
