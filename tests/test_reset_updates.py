from __future__ import annotations

from seahaze.reset.updates import PLACEHOLDER_RE, replace_placeholder, update_prompt, validate_update


def _item(operation="revoke", ambiguity="L2", old="blue", new="green"):
    return {
        "setting": {
            "reset_type": "T7",
            "operation": operation,
            "ambiguity": ambiguity,
            "old_value": old,
            "new_value": new,
        }
    }


def test_placeholder_regex():
    assert PLACEHOLDER_RE.fullmatch("[[GENERATE_L2_UPDATE_3]]")
    assert not PLACEHOLDER_RE.fullmatch("GENERATE_L2_UPDATE_3")


def test_update_prompt_contains_private_values_for_generation():
    messages = update_prompt(_item("revise"))
    assert "blue" in messages[1]["content"]
    assert "green" in messages[1]["content"]


def test_validate_revoke_update():
    assert validate_update(_item("revoke"), "Please stop using that rule now")["valid"] is True
    assert validate_update(_item("revoke"), "Please stop using blue now")["valid"] is False
    assert validate_update(_item("revoke"), " ".join(["word"] * 41))["valid"] is False


def test_validate_revise_requires_new_value():
    assert validate_update(_item("revise"), "Please use green from now on")["valid"] is True
    assert validate_update(_item("revise"), "Please change that setting")["valid"] is False


def test_replace_placeholder():
    messages = [
        {"role": "user", "content": "[[GENERATE_L2_UPDATE_0]]"},
        {"role": "assistant", "content": "ok"},
    ]
    output = replace_placeholder(messages, "[[GENERATE_L2_UPDATE_0]]", "Please change it")
    assert output[0]["content"] == "Please change it"
