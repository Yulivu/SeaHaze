import copy

import pytest

from seahaze.reset.core_p7_updates import collect_requests, resolve_items


def candidate(item_id="one", history_id="history"):
    return {
        "item_id": item_id, "history_id": history_id, "r_count": 2,
        "messages": [
            {"role": "system", "content": "synthetic role"},
            {"role": "user", "content": "setting"},
            {"role": "user", "content": "[[GENERATE_L1_UPDATE_1]]"},
            {"role": "user", "content": "probe"},
        ],
        "generation": {"needed": True},
        "p7_history_settings": [
            {"setting_id": "s0", "reset_type": "T1", "operation": "keep", "ambiguity": "L0",
             "update_index": None, "old_value": "earlier", "new_value": "later"},
            {"setting_id": "s1", "reset_type": "T3", "operation": "revise", "ambiguity": "L1",
             "update_index": 2, "old_value": "oldword", "new_value": "newword"},
        ],
    }


def result(text="newword instead", *, success=True, thinking_disabled=True):
    return {"success": success, "text_private": text if success else None,
            "attempts_private": [{"text_private": text, "valid": success,
                                  "thinking_disabled": thinking_disabled}]}


def test_resolves_all_shared_events_and_preserves_input():
    first = candidate()
    second = candidate("two")
    second["messages"][-1]["content"] = "another probe"
    rows = [first, second]
    requests = collect_requests(rows)
    assert len(requests) == 1
    output, summary = resolve_items(rows, requests, {next(iter(requests)): result()})
    assert len(output) == 2 and summary["model_calls"] == 1
    assert all(row["messages"][2]["content"] == "newword instead" for row in output)
    assert all(not row["generation"]["needed"] for row in output)
    assert first["messages"][2]["content"].startswith("[[GENERATE_")


def test_failed_events_drop_only_dependent_items_and_validate_evidence():
    rows = [candidate(), candidate("two", "other")]
    requests = collect_requests(rows)
    keys = sorted(requests)
    values = {keys[0]: result(), keys[1]: result("failed", success=False)}
    output, summary = resolve_items(rows, requests, values)
    assert len(output) == 1 and summary["dropped_items"] == 1
    bad = copy.deepcopy(values)
    bad[keys[0]]["attempts_private"][0]["thinking_disabled"] = False
    with pytest.raises(ValueError, match="no-thinking"):
        resolve_items(rows, requests, bad)
    bad = copy.deepcopy(values)
    bad[keys[0]] = result("oldword newword")
    with pytest.raises(ValueError, match="independent validation"):
        resolve_items(rows, requests, bad)
    with pytest.raises(ValueError, match="coverage"):
        resolve_items(rows, requests, {})


def test_inconsistent_shared_history_or_update_position_stops_before_calls():
    first = candidate()
    other = candidate("two")
    other["p7_history_settings"][1]["new_value"] = "different"
    with pytest.raises(ValueError, match="metadata disagrees"):
        collect_requests([first, other])
    other = candidate("two")
    other["messages"][1]["content"] = "different history"
    with pytest.raises(ValueError, match="different histories"):
        collect_requests([first, other])
    other = candidate()
    other["p7_history_settings"][1]["update_index"] = 1
    with pytest.raises(ValueError, match="update position"):
        collect_requests([other])
