import pandas as pd

from scripts.reset_p5_forum_clean_pilot import _role_messages


def test_role_messages_requires_alternation() -> None:
    rows = pd.DataFrame(
        [
            {"message_username": "a"},
            {"message_username": "a"},
            {"message_username": "b"},
        ],
        index=[0, 1, 2],
    )
    messages, reasons = _role_messages(
        rows,
        {0: "one", 1: "two", 2: "three"},
    )
    assert messages == [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "three"},
    ]
    assert reasons == ["non_alternating", "short_after_clean"]
