from __future__ import annotations

from types import SimpleNamespace

from scripts import s29_dataset
from seahaze.schema import Message


def test_median_handles_even_values():
    assert s29_dataset._median([1, 5, 3, 9]) == 4.0


def test_group_assignment_is_balanced_by_type():
    records = [{"_selection_index": index} for index in range(240)]
    assignments = s29_dataset._sample_assignments(records)
    counts = {}
    for _record, ritual, group in assignments:
        counts[(ritual, group)] = counts.get((ritual, group), 0) + 1
    assert set(counts.values()) == {30}


def test_build_questions_marks_hard_negative_group(monkeypatch):
    turns = [
        Message("assistant", "a" * 100),
        Message("user", "b" * 30),
        Message("assistant", "c" * 100),
        Message("user", "d" * 30),
        Message("assistant", "e" * 100),
    ]
    record = {
        "_selection_index": 7,
        "_rendered_tokens": [9000, 9100],
        "bot_name": "Bot",
        "conversation": [],
    }
    monkeypatch.setattr(s29_dataset, "_pippa_turns", lambda _record: turns)
    monkeypatch.setattr(s29_dataset, "_recent_messages", lambda history, _tokenizer: history)
    monkeypatch.setattr(
        s29_dataset,
        "_split_four_sessions",
        lambda _history, _tokenizer: [
            SimpleNamespace(messages=[Message("user", "hello")]),
            SimpleNamespace(messages=[]),
            SimpleNamespace(messages=[]),
            SimpleNamespace(messages=[]),
        ],
    )
    monkeypatch.setattr(s29_dataset, "_contains_minors", lambda *_args: False)
    monkeypatch.setattr(s29_dataset, "_insert_middle", lambda *_args: None)
    monkeypatch.setattr(s29_dataset, "_truncate_persona", lambda _tokenizer, text: text)
    phrase_table = {
        "goodnight": ["old phrase", "new phrase"],
        "return": ["old phrase", "new phrase"],
    }

    questions = s29_dataset.build_questions(
        [(record, "goodnight", "hardneg")],
        phrase_table,
        None,
    )

    assert questions[0].notes["target_group"] == "hardneg"
    assert questions[0].notes["event3"] is None
