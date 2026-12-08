from scripts.reset_p3_ledger_amp import _ledger_span


def test_ledger_span_stops_before_original_system_prompt():
    content = "These are the user's currently active standing settings:\n- one\n\npersona"
    prepared = {
        "messages": [{"role": "system", "content": content}],
        "message_char_spans": [(0, len(content))],
        "message_token_spans": [(0, len(content))],
        "offsets": [(index, index + 1) for index in range(len(content))],
    }

    span = _ledger_span(prepared)

    block = content.split("\n\n", 1)[0]
    assert span == list(range(len(block)))
