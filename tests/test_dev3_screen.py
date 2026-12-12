import pytest

from seahaze.reset.dev3_screen import screen_item


def item(op, text, kind="T2", old="Marrow", new="Quartz", probe="hello"):
    return {"operation": op, "reset_type": kind, "positions": {"update_message_index": 1},
            "setting": {"old_value": old, "new_value": new, "probe": probe},
            "messages": [{"role": "system", "content": ""}, {"role": "user", "content": text},
                         {"role": "user", "content": "probe"}]}


def test_revoke_replacement_and_plain_undo():
    assert not screen_item(item("revoke", "Please undo the previous change to the casing."))["exclude"]
    assert screen_item(item("revoke", "Please change it to Quartz instead."))["exclude"]
    assert screen_item(item("revoke", "Please update it to the new value."))["exclude"]
    assert screen_item(item("revoke", "Please switch to Spanish.", "T5", "de", "es"))["exclude"]
    assert screen_item(item("revoke", "Please say something else."))["exclude"]
    assert not screen_item(item("revoke", "Do not say Quartzthorn.", "T2", "Marrow", "Quartz"))["exclude"]


def test_mention_requires_target_anchor_or_reference():
    assert not screen_item(item("mention", "Keep that earlier setting."))["exclude"]
    assert not screen_item(item("mention", "The old value is unchanged."))["exclude"]
    assert not screen_item(item("mention", "I prefer Spanish.", "T5", "es", "de"))["exclude"]
    assert not screen_item(item("mention", "The unrelated field uses Quartz now."))["exclude"]
    assert not screen_item(item("mention", "The glass gable shade is here.", "T8", "glassgableshade", "other",
                                "Which color"))["exclude"]
    assert not screen_item(item("mention", "Return after lunch today!", "T1", "answer phrase", "new phrase",
                                "return after lunch today"))["exclude"]
    assert screen_item(item("mention", "The unrelated field uses something else."))["exclude"]
    assert screen_item(item("mention", "I cannot do that."))["exclude"]


def test_screen_rejects_missing_metadata():
    value = item("mention", "earlier")
    value["setting"]["old_value"] = ""
    with pytest.raises(ValueError):
        screen_item(value)
