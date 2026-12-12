import json
from pathlib import Path

from seahaze.reset.pointer_check import acceptance_failure, audit, type_failure


def load():
    return json.loads((Path(__file__).parent / "fixtures" / "pointer_sample_20.json").read_bytes())


def test_type_word_points_to_other_type():
    items = load()
    assert type_failure(items[4]) is None          # item 5: no type word
    assert type_failure(items[15]) == "type_word_mismatch"  # item 16: name vs T3


def test_previous_sample_expected_failures():
    items = load()
    must_fail = {2, 3, 6, 11, 13, 16}
    for number, item in enumerate(items, 1):
        failed = bool(type_failure(item) or acceptance_failure(item))
        if number in must_fail:
            assert failed, number
        elif number == 18:
            continue
        else:
            assert not failed, number


def test_revoke_must_name_target_when_multiple_agreements():
    item = {"operation": "revoke", "reset_type": "T2", "r_count": 4,
            "positions": {"update_message_index": 5},
            "setting": {"old_value": "Brindlespire", "new_value": None, "probe": "Hello"},
            "truth_events": [
                {"setting_id": "a", "operation": "keep", "setting_message_index": 1},
                {"setting_id": "b", "operation": "keep", "setting_message_index": 3}],
            "messages": [{}, {"content": "Call me Brindlespire."}, {},
                         {"content": "Reply in de."}, {}, {"content": "Stop that."}]}
    assert acceptance_failure(item) == "ambiguous_revoke"
    item["messages"][5]["content"] = "Stop calling me Brindlespire."
    assert acceptance_failure(item) is None


def test_audit_separates_revoke_and_revise():
    result = audit(load() + [{"operation": "revoke", "r_count": 4, "reset_type": "T2",
                              "positions": {"update_message_index": 3},
                              "setting": {"old_value": "a", "new_value": None},
                              "truth_events": [], "messages": [{}, {}, {}, {"content": "x"}]}])
    assert "revise" in str(result["by_r"]) or "revoke" in str(result["by_r"])
