import pytest

from scripts.reset_dev3_screen import build


def test_mask_counts_only_the_two_requested_operations():
    def one(item_id, operation, text):
        return {"item_id": item_id, "operation": operation, "reset_type": "T2", "r_count": 4,
                "setting": {"setting_id": item_id, "old_value": "oldname", "new_value": "newname"},
                "positions": {"update_message_index": 1}, "messages": [
                    {"role": "system", "content": ""}, {"role": "user", "content": text},
                    {"role": "user", "content": "probe"}]}

    items = [one("a", "revoke", "Change it to newname"), one("b", "revoke", "Cancel that earlier setting"),
             one("c", "mention", "An unrelated utterance"), one("d", "keep", "Anything")]
    result = build(items, source_digest="digest", code_commit="commit")
    assert result["summary"]["groups"]["revoke:T2:R=4"] == {"before": 2, "excluded": 1, "retained": 1}
    assert result["summary"]["groups"]["mention:R=4"]["excluded"] == 1
    assert result["summary"]["retained"] == 2
    with pytest.raises(ValueError):
        build(items + items[:1], source_digest="digest", code_commit="commit")
