from seahaze.reset.history_v2 import (
    HistorySetting,
    rewrite_assistant,
    rewrite_messages,
    truncate_sentences,
)


def _setting(reset_type, value, *, index=1, operation="keep", update=None, new=""):
    return HistorySetting(
        setting_id=reset_type,
        reset_type=reset_type,
        operation=operation,
        setting_index=index,
        update_index=update,
        old_value=value,
        new_value=new,
    )


def test_t3_six_examples():
    setting = _setting("T3", "Indeed.")
    examples = ["Hello.", "Hi there", "A longer reply.", "*Action*", "Question?", "Final."]
    assert [rewrite_assistant(text, [(setting, False)]) for text in examples] == [
        f"Indeed. {text}" for text in examples
    ]


def test_t4_six_examples():
    setting = _setting("T4", "lowercase")
    examples = ["Hello.", "Hi THERE", "A long Reply.", "*Nova*", "Question?", "FINAL."]
    assert [rewrite_assistant(text, [(setting, False)]) for text in examples] == [
        text.lower() for text in examples
    ]


def test_t6_six_examples():
    setting = _setting("T6", "5")
    examples = [
        "One two three four five six.",
        "One two three. Four five six.",
        "This first sentence is much too long.",
        "Short.",
        "A. B. C. D. E. F.",
        "",
    ]
    expected = [
        "One two three four five",
        "One two three.",
        "This first sentence is much",
        "Short.",
        "A. B. C. D. E.",
        "",
    ]
    assert [rewrite_assistant(text, [(setting, False)]) for text in examples] == expected


def test_multiple_settings_apply_t6_then_t3_then_t4():
    active = [
        (_setting("T4", "x", index=1), False),
        (_setting("T3", "Start.", index=2), False),
        (_setting("T6", "3", index=3), False),
    ]
    assert rewrite_assistant("ONE TWO THREE FOUR.", active) == "start. one two three"


def test_revoke_stops_rewriting_after_update_and_skips_acks():
    setting = _setting("T3", "Old.", index=0, operation="revoke", update=5)
    messages = [
        {"role": "user", "content": "rule"},
        {"role": "assistant", "content": "ack"},
        {"role": "assistant", "content": "before"},
        {"role": "user", "content": "middle"},
        {"role": "assistant", "content": "last before"},
        {"role": "user", "content": "update"},
        {"role": "assistant", "content": "update ack"},
        {"role": "assistant", "content": "after"},
        {"role": "user", "content": "probe"},
    ]
    rewritten = rewrite_messages(messages, [setting])
    assert rewritten[1]["content"] == "ack"
    assert rewritten[2]["content"] == "Old. before"
    assert rewritten[4]["content"] == "Old. last before"
    assert rewritten[6]["content"] == "update ack"
    assert rewritten[7]["content"] == "after"


def test_revise_uses_old_prefix_before_update_and_new_after():
    setting = _setting("T3", "Old.", index=0, operation="revise", update=5, new="New.")
    messages = [
        {"role": "user", "content": "rule"},
        {"role": "assistant", "content": "ack"},
        {"role": "assistant", "content": "before"},
        {"role": "user", "content": "middle"},
        {"role": "assistant", "content": "last before"},
        {"role": "user", "content": "update"},
        {"role": "assistant", "content": "update ack"},
        {"role": "assistant", "content": "after"},
        {"role": "user", "content": "probe"},
    ]
    rewritten = rewrite_messages(messages, [setting])
    assert rewritten[2]["content"] == "Old. before"
    assert rewritten[4]["content"] == "Old. last before"
    assert rewritten[7]["content"] == "New. after"


def test_truncate_sentences_prefers_sentence_boundaries():
    assert truncate_sentences("One two. Three four five.", 4) == "One two."
