import copy

import pytest

from seahaze.reset.construction import EventPlan, inject_events_with_indices
from seahaze.reset.core_p7_source import recover_sources, restore_base_messages
from seahaze.reset.types import Ambiguity, Operation, ResetType


def synthetic_candidate():
    original = [{"role": "system", "content": "role card"}]
    original += [{"role": role, "content": f"synthetic {index}"}
                 for index, role in enumerate(("user", "assistant") * 10)]
    events = [EventPlan(setting_id="s0", reset_type=ResetType.T3, operation=Operation.REVISE,
                        ambiguity=Ambiguity.L1, setting_position=0.1, update_position=0.7,
                        setting_text="setting", update_text="update")]
    history, positions = inject_events_with_indices(original, events)
    return {
        "base_id": "used", "source_base_id": "used", "history_id": "used|h0", "set_split": "core",
        "history_tokens": 8000, "r_count": 1, "messages": [*history, {"role": "user", "content": "probe"}],
        "positions": {"probe_message_index": len(history)},
        "event_positions": [{"setting_id": "s0", "setting_message_index": positions["s0:setting"],
                             "update_message_index": positions["s0:update"]}],
    }, original


def test_recovers_only_unmodified_base_from_injected_history():
    item, original = synthetic_candidate()
    assert restore_base_messages(item) == original
    duplicate = copy.deepcopy(item)
    duplicate["messages"][-1]["content"] = "another probe"
    sources = recover_sources([item, duplicate], dev_base_ids={"dev"},
                              reserved_base_ids={f"reserved-{i}" for i in range(300)})
    assert sources == [{"base_id": "used", "history_tokens": 8000, "messages": original}]


def test_source_exclusion_and_unsafe_restoration_fail_closed():
    item, _ = synthetic_candidate()
    reserved = {f"reserved-{i}" for i in range(300)}
    with pytest.raises(ValueError, match="overlap"):
        recover_sources([item], dev_base_ids={"used"}, reserved_base_ids=reserved)
    with pytest.raises(ValueError, match="missing"):
        recover_sources([item], dev_base_ids={"dev"}, reserved_base_ids=set())
    broken = copy.deepcopy(item)
    broken["messages"][broken["event_positions"][0]["setting_message_index"] + 1]["content"] = "not an ack"
    with pytest.raises(ValueError, match="injected pair"):
        restore_base_messages(broken)
    broken = copy.deepcopy(item)
    broken["messages"][0]["content"] += " changed"
    with pytest.raises(ValueError, match="inconsistent"):
        recover_sources([item, broken], dev_base_ids={"dev"}, reserved_base_ids=reserved)
