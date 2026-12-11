from copy import deepcopy

import pytest

from scripts.reset_fresh_strict_source_gate import checked, exact_template, original_messages


def item():
    return {"r_count": 1, "operation": "revise", "setting": {"setting_id": "s"},
            "messages": [{"role": "system", "content": "system"},
                         {"role": "user", "content": "setting"}, {"role": "assistant", "content": "ack"},
                         {"role": "user", "content": "source"}, {"role": "assistant", "content": "reply"},
                         {"role": "user", "content": "update"}, {"role": "assistant", "content": "ack"},
                         {"role": "user", "content": "probe"}],
            "event_positions": [{"setting_id": "s", "setting_message_index": 1, "update_message_index": 5}],
            "truth_events": [{"setting_id": "s", "setting_message_index": 1, "update_message_index": 5,
                              "operation": "revise"}],
            "positions": {"setting_message_index": 1, "update_message_index": 5, "probe_message_index": 7}}


def test_source_extraction_and_truth_validation():
    value = item()
    source = original_messages(value)
    assert [entry["content"] for entry in source] == ["system", "source", "reply"]
    changed = deepcopy(value)
    changed["messages"][4]["content"] = "modified reply"
    assert original_messages(changed) != source
    changed["truth_events"][0]["update_message_index"] = 3
    with pytest.raises(ValueError):
        original_messages(changed)


class Template:
    def __init__(self, strip=False):
        self.strip = strip

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        return "".join(f"<{row['role']}>{row['content'].strip() if self.strip else row['content']}"
                       for row in messages)


def test_actual_template_rejects_whitespace_loss():
    messages = [{"role": "system", "content": "system "}, {"role": "user", "content": "prompt"}]
    assert exact_template(Template(), messages)
    assert not exact_template(Template(strip=True), messages)


def test_checked_never_accepts_modified_source():
    value = item()
    value.update({"item_id": "new1", "base_id": "source1", "reset_type": "T3", "design_valid": 1})
    value["setting"].update({"old_value": "hello", "new_value": "hi"})
    source = original_messages(value)
    tokenizers = {"qwen": Template(), "gemma": Template()}
    accepted, failures = checked([value], {"source1": source}, tokenizers)
    assert len(accepted) == 1 and failures == {}
    changed = deepcopy(value)
    changed["messages"][4]["content"] = "modified reply"
    accepted, failures = checked([changed], {"source1": source}, tokenizers)
    assert accepted == [] and failures == {"source_changed": 1}
