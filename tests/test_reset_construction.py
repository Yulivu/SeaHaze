from __future__ import annotations

from collections import Counter

import pytest

from seahaze.reset.construction import (
    build_item_plans,
    inject_events,
    render_setting_text,
    sample_ambiguity,
    sample_operations,
    sample_positions,
    sample_r_count,
)
from seahaze.reset.types import Ambiguity, Operation, ResetType


def test_r_count_uses_frozen_weights():
    import random

    rng = random.Random(20261207)
    counts = Counter(sample_r_count(rng) for _ in range(10_000))
    assert counts[1] / 10_000 == pytest.approx(0.60, abs=0.02)
    assert counts[4] / 10_000 == pytest.approx(0.25, abs=0.02)
    assert counts[8] / 10_000 == pytest.approx(0.15, abs=0.02)


def test_operations_keep_at_least_one_for_multi_rule():
    import random

    rng = random.Random(2)
    for _ in range(100):
        operations = sample_operations(rng, 8)
        assert Operation.KEEP in operations


def test_single_rule_operation_can_be_any_frozen_operation():
    import random

    rng = random.Random(1)
    values = {sample_operations(rng, 1)[0] for _ in range(200)}
    assert values == set((Operation.KEEP, Operation.REVOKE, Operation.REVISE, Operation.MENTION))


def test_l3_only_for_revoke():
    import random

    rng = random.Random(7)
    for operation in (Operation.KEEP, Operation.REVISE, Operation.MENTION):
        values = {sample_ambiguity(rng, operation) for _ in range(100)}
        assert Ambiguity.L3 not in values
    assert Ambiguity.L3 in {sample_ambiguity(rng, Operation.REVOKE) for _ in range(200)}


def test_positions_follow_setting_and_update_windows():
    import random

    positions = sample_positions(random.Random(3), 20)
    assert all(0.02 <= setting <= 0.24 for setting, _update in positions)
    assert all(0.50 <= update <= 0.75 for _setting, update in positions)


def test_render_t1_and_t8_requirements():
    assert "Whenever I say" in render_setting_text(
        ResetType.T1, "good evening", response_phrase="the stars are bright"
    )
    with pytest.raises(ValueError):
        render_setting_text(ResetType.T1, "good evening")
    with pytest.raises(ValueError):
        render_setting_text(ResetType.T8, "green")
    assert "Which color" in render_setting_text(
        ResetType.T8, "green", question="Which color do you prefer"
    )


def test_inject_events_preserves_alternation_shape_and_acknowledgements():
    messages = [
        {"role": "assistant", "content": "opening"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "probe"},
    ]
    _primary, _twins = build_item_plans(["b1"], seed=1, twin_fraction=0)
    from seahaze.reset.construction import EventPlan

    event = EventPlan(
        setting_id="s0",
        reset_type=ResetType.T3,
        operation=Operation.REVISE,
        ambiguity=Ambiguity.L2,
        setting_position=0.2,
        update_position=0.6,
        setting_text=render_setting_text(ResetType.T3, "quietly"),
        update_text="Use a different opening now.",
    )
    changed = inject_events(messages, [event])
    assert len(changed) == len(messages) + 4
    assert changed[-1]["content"] == "probe"
    assert any(message["content"] == event.setting_text for message in changed)
    assert any(message["content"] == event.update_text for message in changed)


def test_build_item_plans_creates_twins_for_non_l0_changes():
    primary, twins = build_item_plans(["a", "b", "c"], seed=20261207, twin_fraction=1.0)
    expected = sum(
        event.operation in {Operation.REVOKE, Operation.REVISE} and event.ambiguity != Ambiguity.L0
        for item in primary
        for event in item.events
    )
    assert len(twins) == expected
    assert all(twin.events[0].ambiguity == Ambiguity.L0 for twin in twins)
