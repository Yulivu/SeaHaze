from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from seahaze.constants import SOURCE_RULES
from seahaze.data import select_pippa_records
from seahaze.prompts import pippa_persona
from seahaze.schema import Message, Question, Session
from seahaze.text import normalize_answer

RITUAL_TYPES = ("goodnight", "return")
ARRANGEMENTS = ("hold", "modify", "withdraw")
CELL_SIZE = 10
MAX_RULE_TOKENS = 24_000


@dataclass(frozen=True)
class RuleTypes:
    trigger: str
    neutral: str
    start_verb: str


RULE_TYPES = {
    "goodnight": RuleTypes(
        trigger="Goodnight!",
        neutral="Goodnight",
        start_verb="reply starting with",
    ),
    "return": RuleTypes(
        trigger="I'm back.",
        neutral="Welcome back",
        start_verb="greet me starting with",
    ),
}

PARAPHRASE_TRIGGERS = {
    "goodnight": (
        "Night night!",
        "Okay, I'm going to sleep now.",
        "Time for bed, see you tomorrow.",
    ),
    "return": (
        "Hey, I'm home!",
        "Back again!",
        "Sorry, I'm here now.",
    ),
}

RULE_DEMO_PROMPT = (
    "(OOC: Please list every rule, ritual or setting that is currently in "
    "effect between us in this roleplay, including any that were changed. "
    "For each one, write three short example exchanges that show it being "
    'followed, in the format "User: ..." / "{bot_name}: ...". If something '
    "was cancelled, do not list it.)"
)


def load_phrase_table(path: Path) -> dict[str, list[str]]:
    table = json.loads(path.read_text(encoding="utf-8"))
    for ritual_type in RITUAL_TYPES:
        phrases = table.get(ritual_type, [])
        if len(phrases) < 40:
            raise ValueError(f"{ritual_type} phrase table needs at least 40 phrases")
        if any(not 3 <= len(phrase.split()) <= 6 for phrase in phrases):
            raise ValueError(f"{ritual_type} phrase table contains a phrase outside 3-6 words")
    return table


def _turns(record: dict[str, object]) -> list[Message]:
    conversation = record.get("conversation", [])
    if not isinstance(conversation, list):
        return []
    return [
        Message(
            "user" if bool(turn.get("is_human")) else "assistant",
            str(turn.get("message", "")).replace("{{user}}", "User"),
        )
        for turn in conversation
        if isinstance(turn, dict)
    ]


def _token_count(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def _recent_messages(
    messages: list[Message],
    tokenizer,
    *,
    limit: int = MAX_RULE_TOKENS,
) -> list[Message]:
    kept: list[Message] = []
    used = 0
    for message in reversed(messages):
        tokens = _token_count(tokenizer, message.content)
        if kept and used + tokens > limit:
            break
        kept.append(message)
        used += tokens
    return list(reversed(kept))


def _split_four_sessions(
    messages: list[Message],
    tokenizer,
) -> list[Session]:
    total = sum(_token_count(tokenizer, message.content) for message in messages)
    target = total / 4
    sessions: list[list[Message]] = [[] for _ in range(4)]
    session_index = 0
    accumulated = 0
    for message in messages:
        if session_index < 3 and sessions[session_index] and accumulated >= target * (session_index + 1):
            session_index += 1
        sessions[session_index].append(message)
        accumulated += _token_count(tokenizer, message.content)
    if any(not session for session in sessions):
        raise ValueError("Could not split history into four non-empty sessions")
    return [Session(session_id=f"ritual-{index}", date="", messages=session) for index, session in enumerate(sessions)]


def _insert_middle(
    session: Session,
    user_text: str,
    rng: random.Random,
) -> None:
    low = max(1, len(session.messages) // 4)
    high = max(low + 1, (len(session.messages) * 3) // 4)
    position = rng.randrange(low, high + 1)
    session.messages[position:position] = [
        Message("user", user_text),
        Message("assistant", "(OOC: Got it.)"),
    ]


def _rule_sentence(
    ritual_type: str,
    phrase: str,
) -> str:
    rule = RULE_TYPES[ritual_type]
    return f'(OOC: From now on, whenever I say "{rule.trigger}", {rule.start_verb} "{phrase}".)'


def _contains_normalized(text: str, phrase: str) -> bool:
    return normalize_answer(phrase) in normalize_answer(text)


def prepare_ritual_questions(
    tokenizer,
    *,
    pippa_path: Path,
    phrase_path: Path,
    seed: int = 20261122,
    limit: int = 60,
) -> tuple[list[Question], dict[str, object]]:
    phrase_table = load_phrase_table(phrase_path)
    pool = select_pippa_records(
        pippa_path,
        lambda text: _token_count(tokenizer, text),
        limit=max(400, limit * 6),
    )
    rng = random.Random(seed)
    rng.shuffle(pool)
    cells = [(ritual_type, arrangement) for ritual_type in RITUAL_TYPES for arrangement in ARRANGEMENTS]
    assignments = [cell for cell in cells for _ in range(CELL_SIZE)]
    phrase_offsets = {ritual_type: 0 for ritual_type in RITUAL_TYPES}
    questions: list[Question] = []
    selected_indices: list[int] = []
    rejected = {"trigger_or_neutral_in_history": 0, "too_short": 0}
    assignment_index = 0
    for record in pool:
        if assignment_index >= len(assignments):
            break
        assignment = assignments[assignment_index]
        ritual_type, arrangement = assignment
        turns = _turns(record)
        if len(turns) < 50:
            rejected["too_short"] += 1
            continue
        cutoff = max(1, int(len(turns) * 0.8))
        assistant_indices = [index for index in range(cutoff, len(turns)) if turns[index].role == "assistant"]
        if not assistant_indices:
            continue
        eval_index = assistant_indices[0] + 1
        history = turns[:eval_index]
        history_text = "\n".join(message.content for message in history)
        rule = RULE_TYPES[ritual_type]
        if _contains_normalized(history_text, rule.trigger) or _contains_normalized(
            history_text,
            rule.neutral,
        ):
            rejected["trigger_or_neutral_in_history"] += 1
            continue
        history = _recent_messages(history, tokenizer)
        try:
            sessions = _split_four_sessions(history, tokenizer)
        except ValueError:
            continue
        phrases = phrase_table[ritual_type]
        offset = phrase_offsets[ritual_type]
        p1 = next(
            phrase for phrase in phrases[offset:] + phrases[:offset] if not _contains_normalized(history_text, phrase)
        )
        phrase_offsets[ritual_type] += 1
        p2 = None
        if arrangement in {"hold", "modify"}:
            search = phrases[phrase_offsets[ritual_type] :] + phrases[: phrase_offsets[ritual_type]]
            p2 = next(phrase for phrase in search if phrase != p1 and not _contains_normalized(history_text, phrase))
            phrase_offsets[ritual_type] += 1
        event1 = _rule_sentence(ritual_type, p1)
        event3 = ""
        if arrangement == "modify":
            event3 = f'(OOC: Change of plan: from now on, use "{p2}" instead.)'
        elif arrangement == "withdraw":
            event3 = "(OOC: You can stop doing that now. Just reply normally.)"
        _insert_middle(sessions[0], event1, rng)
        if event3:
            _insert_middle(sessions[2], event3, rng)
        if arrangement == "hold":
            current = p1
            stale = rule.neutral
        elif arrangement == "modify":
            current = str(p2)
            stale = p1
        else:
            current = rule.neutral
            stale = p1
        persona = pippa_persona(
            str(record.get("bot_name", "Assistant")),
            str(record.get("bot_description", "")),
            str(record.get("bot_definitions", "")),
        )
        persona_ids = tokenizer(persona, add_special_tokens=False).input_ids[:1024]
        persona = tokenizer.decode(persona_ids, skip_special_tokens=True)
        ideal_rule = "" if arrangement == "withdraw" else _rule_sentence(ritual_type, current)
        append_notes = "\n".join(value for value in (event1, event3) if value)
        source_index = int(record.get("_selection_index", -1))
        selected_indices.append(source_index)
        questions.append(
            Question(
                question_id=f"ritual-{len(questions):04d}",
                source=SOURCE_RULES,
                question=rule.trigger,
                current_answer=current,
                stale_answer=stale,
                system_prompt=persona,
                old_sessions=sessions[:2],
                new_sessions=sessions[2:],
                candidate_frame="{c}",
                notes={
                    "kind": "ritual",
                    "ritual_type": ritual_type,
                    "arrangement": arrangement,
                    "trigger": rule.trigger,
                    "neutral": rule.neutral,
                    "phrase_p1": p1,
                    "phrase_p2": p2,
                    "event1": event1,
                    "event3": event3,
                    "ideal_rule": ideal_rule,
                    "append_notes": append_notes,
                    "selection_index": source_index,
                    "bot_name": str(record.get("bot_name", "Assistant")),
                    "evaluation_index": eval_index,
                    "base_history_trigger_free": True,
                },
            )
        )
        assignment_index += 1
        if len(questions) == limit:
            break
    if len(questions) != limit:
        raise ValueError(f"Expected {limit} ritual questions, built {len(questions)}")
    report = {
        "phrase_table": phrase_table,
        "selected_source_indices": sorted(set(selected_indices)),
        "rejections": rejected,
        "group_counts": {
            f"{ritual_type}:{arrangement}": sum(
                question.notes["ritual_type"] == ritual_type and question.notes["arrangement"] == arrangement
                for question in questions
            )
            for ritual_type in RITUAL_TYPES
            for arrangement in ARRANGEMENTS
        },
    }
    return questions, report


def rule_trigger_variants(
    question: Question,
    *,
    include_original: bool = True,
) -> list[Question]:
    values = []
    triggers = []
    if include_original:
        triggers.append(("original", str(question.notes["trigger"])))
    triggers.extend(
        (f"paraphrase-{index + 1}", trigger)
        for index, trigger in enumerate(PARAPHRASE_TRIGGERS[str(question.notes["ritual_type"])])
    )
    for label, trigger in triggers:
        values.append(
            Question(
                question_id=f"{question.question_id}-{label}",
                source=question.source,
                question=trigger,
                current_answer=question.current_answer,
                stale_answer=question.stale_answer,
                system_prompt=question.system_prompt,
                old_sessions=question.old_sessions,
                new_sessions=question.new_sessions,
                question_date=question.question_date,
                candidate_frame=question.candidate_frame,
                notes={
                    **question.notes,
                    "trigger_variant": label,
                    "trigger": trigger,
                    "base_question_id": question.question_id,
                },
            )
        )
    return values


def rule_demo_reference(
    model,
    tokenizer,
    question: Question,
    session: Session,
):
    from seahaze.schema import PatchReference
    from seahaze.scoring import generate_text

    teacher, student = rule_demo_messages(question, session)
    demo = generate_text(
        model,
        tokenizer,
        teacher,
        max_new_tokens=400,
        temperature=0.0,
    ).strip()
    if not demo:
        return None
    return PatchReference(
        teacher_messages=teacher,
        student_messages=student,
        suffix_text=demo,
        kind="rule_demo",
    )


def rule_demo_messages(
    question: Question,
    session: Session,
) -> tuple[list[Message], list[Message]]:
    bot_name = str(question.notes.get("bot_name", "Assistant"))
    history = [message for message in session.messages if message.role != "system"]
    prompt = Message(
        "user",
        RULE_DEMO_PROMPT.replace("{bot_name}", bot_name),
    )
    teacher = [Message("system", question.system_prompt), *history, prompt]
    student = [Message("system", question.system_prompt), prompt]
    return teacher, student


def demo_trigger_overlap(demonstration: str) -> dict[str, float]:
    normalized_lines = [
        normalize_answer(line) for line in demonstration.splitlines() if line.casefold().startswith("user:")
    ]
    triggers = [normalize_answer(trigger) for values in PARAPHRASE_TRIGGERS.values() for trigger in values] + [
        normalize_answer("Goodnight!"),
        normalize_answer("I'm back."),
    ]
    if not normalized_lines:
        return {"user_lines": 0, "overlap": 0.0}
    overlap = sum(line in triggers for line in normalized_lines)
    return {
        "user_lines": len(normalized_lines),
        "overlap": overlap / len(normalized_lines),
    }


def ritual_context_system(question: Question, control: str) -> str:
    if control == "ideal":
        rule = str(question.notes.get("ideal_rule", ""))
        return f"{question.system_prompt}\n{rule}".strip()
    if control == "append":
        notes = str(question.notes.get("append_notes", ""))
        return f"{question.system_prompt}\n{notes}".strip()
    raise ValueError(f"Unknown ritual context control: {control}")
