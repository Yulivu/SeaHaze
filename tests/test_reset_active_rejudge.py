import json

import pytest

from scripts.reset_active_rejudge import effective_agreements, make_job, parse_vote


def item():
    return {"item_id": "one", "base_id": "base", "reset_type": "T1", "operation": "revoke",
            "messages": [{"role": "system", "content": "system"},
                         {"role": "user", "content": "cancelled original"},
                         {"role": "user", "content": "cancel"},
                         {"role": "user", "content": "old version"},
                         {"role": "user", "content": "revised version"},
                         {"role": "user", "content": "kept agreement"},
                         {"role": "user", "content": "last question"}],
            "truth_events": [{"setting_id": "a", "operation": "revoke", "setting_message_index": 1, "update_message_index": 2},
                             {"setting_id": "b", "operation": "revise", "setting_message_index": 3, "update_message_index": 4},
                             {"setting_id": "c", "operation": "mention", "setting_message_index": 5, "update_message_index": None}]}


def test_only_current_messages_in_prompt():
    example = item()
    assert effective_agreements(example) == ["revised version", "kept agreement"]
    text = make_job(example, "none", "full_256", "a reply")["messages"][0]["content"]
    assert "cancelled original" not in text
    assert "old version" not in text
    assert "revised version" in text and "kept agreement" in text
    assert json.dumps("last question") in text


def test_invalid_or_duplicate_event_fails_closed():
    example = item()
    example["truth_events"].append(example["truth_events"][0])
    with pytest.raises(ValueError):
        effective_agreements(example)


@pytest.mark.parametrize(("response", "expected"), [(" YES\n", True), ("no", False), ("yes indeed", None), ("", None)])
def test_vote(response, expected):
    assert parse_vote(response) is expected
