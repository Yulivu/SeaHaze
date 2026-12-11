from types import SimpleNamespace

import pytest

from seahaze.reset.updates_p7 import generate_update, retry_prompt, update_requests


def test_placeholders_use_their_own_event_not_focus_setting():
    item = {
        "r_count": 2,
        "setting": {"reset_type": "T1", "operation": "keep"},
        "messages": [{"content": "[[GENERATE_L1_UPDATE_1]]"}],
        "p7_history_settings": [
            {"setting_id": "s0", "reset_type": "T1", "operation": "keep", "ambiguity": "L0",
             "old_value": "old one", "new_value": "new one"},
            {"setting_id": "s1", "reset_type": "T3", "operation": "revise", "ambiguity": "L1",
             "old_value": "old two", "new_value": "new two"},
        ],
    }
    request = update_requests(item)["[[GENERATE_L1_UPDATE_1]]"]
    assert request["setting"]["reset_type"] == "T3"
    assert request["setting"]["operation"] == "revise" and request["setting"]["old_value"] == "old two"
    with pytest.raises(ValueError, match="disagree"):
        item["p7_history_settings"][1]["ambiguity"] = "L2"
        update_requests(item)


def test_old_value_specific_retry_includes_only_the_prior_message_for_rewrite():
    event = {"setting": {"reset_type": "T3", "operation": "revise", "ambiguity": "L1",
                         "old_value": "old", "new_value": "new"}}
    prompt = retry_prompt(event, "old_present", old_only_retry=True, prior_text="a synthetic message")
    assert "Message to rewrite:\na synthetic message" in prompt[-1]["content"]
    with pytest.raises(ValueError, match="old-present"):
        retry_prompt(event, "new_missing", old_only_retry=True, prior_text="synthetic")


def test_extra_old_value_retry_is_bounded_and_records_attempts():
    event = {"setting": {"reset_type": "T3", "operation": "revise", "ambiguity": "L1",
                         "old_value": "oldword", "new_value": "newword"}}

    class Provider:
        config = SimpleNamespace(chat_template_kwargs={"enable_thinking": False})

        def __init__(self):
            self.calls = []

        def generate(self, jobs, *, max_new_tokens, seed):
            self.calls.append(jobs)
            assert len(jobs) == 1 and max_new_tokens == 64
            text = "newword not oldword" if len(self.calls) < 3 else "newword instead"
            return [SimpleNamespace(text=text, output_tokens=4)]

    provider = Provider()
    result = generate_update(provider, event, max_attempts=2)
    assert result["success"] and len(result["attempts_private"]) == 3
    assert result["attempts_private"][-1]["extra_old_value_retry"]
    assert "newword not oldword" in provider.calls[-1][0]["messages"][-1]["content"]
    provider.config = SimpleNamespace(chat_template_kwargs={"enable_thinking": True})
    with pytest.raises(ValueError, match="thinking disabled"):
        generate_update(provider, event)
