from __future__ import annotations

from scripts import s28_gpu


def _history():
    return [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "target"},
        {"role": "assistant", "content": "ack-target"},
        {"role": "user", "content": "filler"},
        {"role": "assistant", "content": "ack-filler"},
        {"role": "user", "content": "update"},
        {"role": "assistant", "content": "ack-update"},
    ]


def test_update_near_moves_pair_to_history_end():
    output = s28_gpu._transform_history(
        _history(),
        target_index=1,
        update_index=5,
        target_text="target",
        update_text="update",
        condition="update-near",
    )

    assert output[-2:] == [
        {"role": "user", "content": "update"},
        {"role": "assistant", "content": "ack-update"},
    ]
    assert not any(message["content"] == "update" for message in output[:-2])


def test_both_near_keeps_target_before_update():
    output = s28_gpu._transform_history(
        _history(),
        target_index=1,
        update_index=5,
        target_text="target",
        update_text="update",
        condition="both-near",
    )

    assert [message["content"] for message in output[-4:]] == [
        "target",
        "ack-target",
        "update",
        "ack-update",
    ]


def test_update_only_removes_target_pair():
    output = s28_gpu._transform_history(
        _history(),
        target_index=1,
        update_index=5,
        target_text="target",
        update_text="update",
        condition="update-only",
    )

    assert all(message["content"] != "target" for message in output)
    assert any(message["content"] == "update" for message in output)


def test_validate_final_requires_original_last_question():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "trigger"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "question"},
    ]
    s28_gpu._validate_final(messages, "question", 0)


def test_validate_final_preserves_existing_nonalternating_history():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "assistant", "content": "assistant-1"},
        {"role": "assistant", "content": "assistant-2"},
        {"role": "user", "content": "trigger"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "question"},
    ]

    s28_gpu._validate_final(messages, "question", 1)


def test_condition_names_are_safe_in_row_paths():
    assert s28_gpu._safe("update-near") == "update-near"
