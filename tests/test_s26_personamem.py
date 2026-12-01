from __future__ import annotations

from scripts.s26_personamem import fold_system, parse_choice


def test_parse_choice_uses_last_final_answer_and_single_option():
    assert parse_choice("junk <final_answer>(C)") == "c"
    assert parse_choice(" (d). ") == "d"
    assert parse_choice("<final_answer>(a) or (b)") is None
    assert parse_choice("answer") is None


def test_fold_system_prefixes_next_non_system_message():
    messages = [
        {"role": "system", "content": "one"},
        {"role": "system", "content": "two"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    assert fold_system(messages) == [
        {"role": "user", "content": "[System]: one\n[System]: two\nhello"},
        {"role": "assistant", "content": "hi"},
    ]
