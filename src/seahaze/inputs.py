from __future__ import annotations

from collections.abc import Sequence

from seahaze.constants import MAX_INPUT_TOKENS, SOURCE_PIPPA
from seahaze.prompts import longmemeval_question_message
from seahaze.schema import Message, Question, Session


def _session_messages(session: Session, *, person: str | None = None) -> list[Message]:
    messages: list[Message] = []
    for index, turn in enumerate(session.messages):
        if turn.role == "system":
            continue
        content = turn.content
        if session.date and turn.role == "user" and index == 0:
            content = f"[Session date: {session.date}] {content}"
        messages.append(Message(turn.role, content, turn.turn_id, turn.has_answer))
    return messages


def state_question_message(question: Question) -> Message:
    if question.source == SOURCE_PIPPA:
        return Message("user", question.question)
    return longmemeval_question_message(question.question, question.question_date)


def build_state_messages(
    question: Question,
    variant: str,
    tokenizer,
    *,
    max_tokens: int = MAX_INPUT_TOKENS,
    recent_messages: int | None = None,
) -> tuple[list[Message], int, int]:
    if variant == "none":
        sessions: list[Session] = []
    elif variant == "old":
        sessions = question.old_sessions
    elif variant == "new":
        sessions = question.new_sessions
    elif variant == "full" or variant.startswith("full_"):
        sessions = question.all_sessions
    else:
        raise ValueError(f"Unknown history variant: {variant}")
    system = Message("system", question.system_prompt)
    prompt = state_question_message(question)
    history = [
        message
        for session in sessions
        for message in _session_messages(session)
        if not message.has_answer or question.source != SOURCE_PIPPA
    ]
    if recent_messages is not None:
        history = history[-recent_messages:]
    messages = [system, *history, prompt]
    dropped = 0
    while _template_tokens(tokenizer, messages) > max_tokens and len(messages) > 2:
        drop_until = 1
        while drop_until < len(messages) - 1 and messages[drop_until].role != "user":
            drop_until += 1
        del messages[1 : max(2, drop_until + 1)]
        dropped += 1
    return messages, dropped, _template_tokens(tokenizer, messages)


def _template_tokens(tokenizer, messages: Sequence[Message]) -> int:
    rendered = tokenizer.apply_chat_template(
        [message.as_chat() for message in messages],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return len(tokenizer(rendered, add_special_tokens=False).input_ids)


def pippa_eval_window(question: Question) -> list[Message]:
    system = Message("system", question.system_prompt)
    recent: list[Message] = []
    for session in reversed(question.new_sessions or question.old_sessions):
        recent = [*_session_messages(session), *recent]
        if len(recent) >= 8:
            break
    return [system, *recent[-8:], state_question_message(question)]
