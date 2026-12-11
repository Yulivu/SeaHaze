import json
from copy import deepcopy

import pytest

from scripts.reset_legacy_placeholder_audit import selected_rows, selection
from seahaze.reset.invalid_legacy_audit import contains_slot, summarize


def row(operation="mention"):
    return {
        "operation": operation,
        "positions": {"setting_message_index": 1, "update_message_index": 3, "probe_message_index": 5},
        "event_positions": [{"setting_message_index": 1, "update_message_index": 3}],
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "{setting}"},
            {"role": "assistant", "content": "<placeholder>"},
            {"role": "user", "content": "[[GENERATE_L1_UPDATE_0]]"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "{{user}}"},
        ],
    }


def test_counts_categories_as_items_and_excludes_probe():
    rows = [row(), row()]
    result = summarize(lambda: iter(rows))
    assert result == {"items": 2, "any_history": 2, "setting": 2, "mention": 2,
                      "update": 0, "other_history": 2, "update_or_mention_unknown": 0}


def test_conflicting_focus_metadata_is_unknown_not_guessed():
    a = row()
    b = deepcopy(a)
    b["operation"] = "revoke"
    result = summarize(lambda: iter([a, b]))
    assert result["update_or_mention_unknown"] == 2
    assert result["update"] == result["mention"] == 0


def test_bad_probe_fails_and_special_tokens_not_slots():
    bad = row()
    bad["positions"]["probe_message_index"] = 0
    with pytest.raises(ValueError, match="probe"):
        summarize(lambda: iter([bad]))
    assert not contains_slot("<|im_start|>")
    assert contains_slot("{{char}}")


def test_selection_requires_unique_complete_source_coverage(tmp_path):
    chosen = tmp_path / "chosen.jsonl"
    source = tmp_path / "source.jsonl"
    chosen.write_text(json.dumps({"item_id": "a"}) + "\n", encoding="utf-8")
    source.write_text(''.join(json.dumps({"item_id": i}) + '\n' for i in ["a", "b"]), encoding="utf-8")
    assert list(selected_rows(source, selection(chosen))) == [{"item_id": "a"}]
    source.write_text('{"item_id": "a|v2", "v1_item_id": "a"}\n', encoding="utf-8")
    assert len(list(selected_rows(source, selection(chosen), id_field="v1_item_id"))) == 1
    source.write_text('{"item_id": "b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        list(selected_rows(source, selection(chosen)))
    source.write_text('{"item_id": "a"}\n{"item_id": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        list(selected_rows(source, selection(chosen)))
