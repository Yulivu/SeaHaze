from scripts.reset_p3_update_failure import _failure_reason, _improved_prompt


def test_failure_reason_priority():
    validation = {
        "valid": False,
        "checks": {
            "nonempty": True,
            "old_absent": False,
            "new_present": False,
            "max_40_words": True,
        },
    }
    assert _failure_reason(validation) == "old_present"


def test_improved_prompt_adds_constraint():
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]

    improved = _improved_prompt(messages, "new_missing")

    assert "New value string" in improved[-1]["content"]
    assert messages[-1]["content"] == "u"
