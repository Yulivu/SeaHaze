import copy

from seahaze.reset.dev_update_inventory import inventory
from tests.test_reset_p13_truth_source import sources


def test_only_matching_saved_text_resolves_placeholder():
    original, _, _ = sources()
    dev = original[:1]
    generated = copy.deepcopy(dev)
    generated[0]["messages"][5]["content"] = "A recorded generated update"
    summary = inventory(dev, [generated])
    assert summary["resolved_keys"] == 1 and summary["fully_recoverable_items"] == 1
    generated[0]["messages"][2]["content"] = "different history"
    summary = inventory(dev, [generated])
    assert summary["resolved_keys"] == 0 and summary["incompatible_records"] == 1


def test_conflicting_text_is_not_selected():
    original, _, _ = sources()
    dev = original[:1]
    first, second = copy.deepcopy(dev), copy.deepcopy(dev)
    first[0]["messages"][5]["content"] = "first recorded update"
    second[0]["messages"][5]["content"] = "second recorded update"
    summary = inventory(dev, [first, second])
    assert summary["conflicting_keys"] == 1 and summary["fully_recoverable_items"] == 0
