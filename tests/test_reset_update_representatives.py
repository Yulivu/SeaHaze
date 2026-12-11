import copy

import pytest

from seahaze.reset.update_representatives import focus_representatives
from tests.test_reset_p13_truth_source import sources


def test_selects_the_focus_not_first_history_item():
    original, _, _ = sources()
    first, second = original
    first["setting"].update(ambiguity="L1", old_value="old", new_value="new")
    first["ambiguity"] = "L1"
    second["setting"]["ambiguity"] = "L0"
    second["ambiguity"] = "L0"
    representatives = focus_representatives([second, first])
    assert len(representatives) == 1
    assert next(iter(representatives.values()))["item"]["item_id"] == first["item_id"]


def test_missing_or_conflicting_focus_fails_closed():
    original, _, _ = sources()
    first, second = original
    first["setting"].update(ambiguity="L1", old_value="old", new_value="new")
    first["ambiguity"] = "L1"
    second["setting"]["ambiguity"] = "L0"
    second["ambiguity"] = "L0"
    with pytest.raises(ValueError, match="missing update placeholder"):
        focus_representatives([second])
    conflicting = copy.deepcopy(first)
    conflicting["setting"]["new_value"] = "different"
    with pytest.raises(ValueError, match="conflicting update focus"):
        focus_representatives([first, conflicting])
