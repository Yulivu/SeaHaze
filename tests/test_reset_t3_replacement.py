import copy

import pytest

from seahaze.reset.construction import render_setting_text
from seahaze.reset.history_v2 import build_dev_v2
from seahaze.reset.t3_replacement import prepare_replacements, resolve_replacements
from seahaze.reset.types import ResetType


def source(item_id, ambiguity, *, twin_of=None, twin_item_id=None):
    old = "old opening"
    update = render_setting_text(ResetType.T3, old) if ambiguity == "L0" else "different prior update"
    return {
        "item_id": item_id, "base_id": "base", "r_count": 1, "reset_type": "T3", "operation": "revise",
        "ambiguity": ambiguity, "twin_of": twin_of, "twin_item_id": twin_item_id,
        "setting": {"setting_id": "s0", "reset_type": "T3", "operation": "revise", "ambiguity": ambiguity,
                    "old_value": old, "new_value": old, "check_kind": "start"},
        "positions": {"setting_message_index": 1, "update_message_index": 5, "probe_message_index": 9},
        "messages": [{"role": "system", "content": "role card"},
                     {"role": "user", "content": render_setting_text(ResetType.T3, old)},
                     {"role": "assistant", "content": "acknowledged"},
                     {"role": "user", "content": "ordinary user"},
                     {"role": "assistant", "content": "ordinary assistant"},
                     {"role": "user", "content": update},
                     {"role": "assistant", "content": "acknowledged"},
                     {"role": "user", "content": "ordinary user two"},
                     {"role": "assistant", "content": "ordinary assistant two"},
                     {"role": "user", "content": "question"}],
    }


def test_reconstructs_from_v1_preserves_twins_and_requires_judges():
    v1 = [source("a", "L1", twin_item_id="b"), source("b", "L0", twin_of="a")]
    v2, _ = build_dev_v2(v1)
    before = copy.deepcopy((v1, v2))
    candidates, jobs = prepare_replacements(v1, v2, {"T3": ["old opening", "new opening"]}, expected=2)
    assert (v1, v2) == before
    assert len(jobs) == 1
    first, second = candidates
    assert first["setting"]["new_value"] == second["setting"]["new_value"] == "new opening"
    assert first["twin_item_id"] == second["item_id"]
    assert second["twin_of"] == first["item_id"]
    assert first["messages"][4]["content"].startswith("old opening ")
    assert first["messages"][8]["content"].startswith("new opening ")
    with pytest.raises(ValueError, match="coverage"):
        resolve_replacements(candidates, {})
    with pytest.raises(ValueError, match="invalid generated"):
        resolve_replacements(candidates, {first["item_id"]: "old opening"})
    resolved = resolve_replacements(candidates, {first["item_id"]: "Please start with new opening."})
    assert all(row["replacement_judges_pending"] for row in resolved)
    assert not any(row["replacement_pending_generation"] for row in resolved)


def test_rejects_unverified_originals_and_nondefective_source():
    v1 = [source("a", "L0")]
    v2, _ = build_dev_v2(v1)
    bad = copy.deepcopy(v2)
    bad[0]["messages"][8]["content"] += " changed"
    with pytest.raises(ValueError, match="replay mismatch"):
        prepare_replacements(v1, bad, {"T3": ["new opening"]}, expected=1)
    v1[0]["setting"]["new_value"] = "already different"
    v2, _ = build_dev_v2(v1)
    with pytest.raises(ValueError, match="same-value"):
        prepare_replacements(v1, v2, {"T3": ["new opening"]}, expected=1)
