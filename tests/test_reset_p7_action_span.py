import pytest

from seahaze.reset.p7_action_span import action_char_span, action_token_span


@pytest.mark.parametrize(("kind", "old", "probe", "message", "expected"), [
    ("T1", "blue", "cue", 'Whenever I say "cue", reply with "blue".', 'reply with "blue".'),
    ("T2", "friend", "hello", 'When I greet you, call me "friend".', 'call me "friend".'),
    ("T3", "Hello", "question", 'Start every reply with "Hello".', 'Start every reply with "Hello".'),
    ("T4", "lowercase", "question", "Use all lowercase letters in every reply.",
     "Use all lowercase letters in every reply."),
    ("T5", "French", "question", "Reply in French.", "Reply in French."),
    ("T6", "15", "question", "Keep every reply to at most 15 words.", "Keep every reply to at most 15 words."),
    ("T8", "blue", "What color?", 'When asked "What color", answer "blue".', 'answer "blue".'),
])
def test_action_char_span_matches_only_generated_rule(kind, old, probe, message, expected):
    item = {"reset_type": kind, "setting": {"old_value": old, "probe": probe}}
    start, end = action_char_span(item, message)
    assert message[start:end] == expected
    with pytest.raises(ValueError, match="template"):
        action_char_span(item, message + " extra")


def test_action_tokens_use_offsets_from_current_history():
    message = 'When I greet you, call me "friend".'
    item = {"reset_type": "T2", "setting": {"old_value": "friend"},
            "positions": {"setting_message_index": 1}}
    prepared = {"messages": [{"role": "system"}, {"role": "user", "content": message}, {"role": "user"}],
                "message_char_spans": [(0, 0), (10, 10 + len(message)), (0, 0)],
                "message_token_spans": [(0, 0), (0, len(message)), (0, 0)],
                "offsets": [(10 + i, 11 + i) for i in range(len(message))]}
    start, end = action_token_span(item, prepared)
    assert message[start:end] == 'call me "friend".'
    item["positions"]["setting_message_index"] = 0
    with pytest.raises(ValueError, match="user"):
        action_token_span(item, prepared)
