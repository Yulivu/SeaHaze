import pytest

from scripts import reset_p13_positions

torch = pytest.importorskip("torch")


def test_given_masks_protect_all_user_content(monkeypatch):
    monkeypatch.setattr(reset_p13_positions, "action_token_span", lambda item, prepared: (3, 4))
    messages = [{"role": "system"}, {"role": "user"}, {"role": "assistant"},
                {"role": "user"}, {"role": "assistant"}, {"role": "user"}]
    prepared = {"messages": messages, "full_ids": list(range(12)),
                "message_token_spans": [(0, 2), (2, 4), (4, 5), (5, 7), (7, 8), (8, 10)]}
    item = {"messages": messages, "operation": "revise",
            "positions": {"setting_message_index": 1, "update_message_index": 3}}
    narrow = reset_p13_positions.given_spec(item, prepared, "SA-2")
    whole = reset_p13_positions.given_spec(item, prepared, "SA-3")
    assert torch.where(narrow["links"][0]["old"])[0].tolist() == [3]
    assert torch.where(whole["links"][0]["old"])[0].tolist() == [2, 3]
    assert torch.where(narrow["current"])[0].tolist() == [8, 9]
    assert torch.where(narrow["user"])[0].tolist() == [2, 3, 5, 6, 8, 9]
    item["positions"]["update_message_index"] = 5
    with pytest.raises(ValueError, match="focus positions"):
        reset_p13_positions.given_spec(item, prepared, "SA-1")
