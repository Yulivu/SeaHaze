from scripts.reset_legacy_slot_types import summarize


def test_other_history_is_per_item_union_with_overlapping_types():
    row = {"messages": [{"content": "{{user}} {{char}} {{user}}"},
                        {"content": "{{ignored}}"}, {"content": "{{ USER }} {foo}"},
                        {"content": "probe"}],
           "positions": {"probe_message_index": 3, "setting_message_index": 1}}
    assert summarize([row]) == {"items": 1, "any_other_history": 1, "user": 1, "char": 1, "other": 1}


def test_p0b_excludes_all_event_positions():
    row = {"messages": [{"content": "{{user}}"}, {"content": "{{char}}"},
                        {"content": "{foo}"}, {"content": "probe"}],
           "evaluation_index": 3, "rule_index": 0, "update_index": 1, "mention_index": None}
    assert summarize([row], p0b=True, expected=1) == {
        "items": 1, "any_other_history": 1, "user": 0, "char": 0, "other": 1}
