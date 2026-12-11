import copy

import pytest

from seahaze.reset.dev_repair_preparation import prepare_dev_repair
from seahaze.reset.history_v2 import build_dev_v2
from tests.test_reset_p13_truth_source import sources


def inputs(old="old", new="new"):
    original, _, _ = sources()
    first, second = original
    first["setting"].update(ambiguity="L1", old_value=old, new_value=new)
    first["ambiguity"] = "L1"
    second["setting"]["ambiguity"] = "L0"
    second["ambiguity"] = "L0"
    v1 = [copy.deepcopy(first)]
    v2, _ = build_dev_v2(v1)
    return original, v1, v2, copy.deepcopy(v2)


def test_prepares_only_satisfiable_focused_requests_and_freezes_membership():
    original, v1, v2, selected = inputs()
    result = prepare_dev_repair(original, v1, v2, selected, expected_keys=1, expected_same=0)
    assert result["selected_v2_ids_private"] == [v2[0]["item_id"]]
    assert len(result["requests_private"]) == 1
    assert result["requests_private"][0]["item_private"]["setting"]["new_value"] == "new"
    assert result["updates_generated"] == result["histories_rebuilt"] == 0
    assert result["judges_complete"] is False


def test_same_value_is_held_out_and_overlap_fails():
    original, v1, v2, selected = inputs(old="same", new="same")
    result = prepare_dev_repair(original, v1, v2, selected, expected_keys=1, expected_same=1)
    assert not result["requests_private"] and len(result["same_value_keys_private"]) == 1
    original, v1, v2, selected = inputs(old="old", new="old new")
    with pytest.raises(ValueError, match="overlapping"):
        prepare_dev_repair(original, v1, v2, selected, expected_keys=1, expected_same=0)


def test_source_replay_and_membership_must_be_exact():
    original, v1, v2, selected = inputs()
    v1[0]["messages"][0]["content"] = "different"
    with pytest.raises(ValueError, match="construction history"):
        prepare_dev_repair(original, v1, v2, selected, expected_keys=1, expected_same=0)
    original, v1, v2, selected = inputs()
    selected[0]["operation"] = "keep"
    with pytest.raises(ValueError, match="membership"):
        prepare_dev_repair(original, v1, v2, selected, expected_keys=1, expected_same=0)
    original, v1, v2, selected = inputs()
    with pytest.raises(ValueError, match="key coverage"):
        prepare_dev_repair(original, v1, v2, selected, expected_keys=2, expected_same=0)
