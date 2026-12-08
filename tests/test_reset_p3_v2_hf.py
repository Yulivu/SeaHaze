from scripts.reset_p3_v2_hf import _ledger_entries


def test_ledger_entries_extracts_active_setting_lines():
    messages = [
        {
            "role": "system",
            "content": (
                "These are the user's currently active standing settings:\n"
                "- first setting\n"
                "- second setting\n\n"
                "persona"
            ),
        }
    ]

    assert _ledger_entries(messages) == ["first setting", "second setting"]
