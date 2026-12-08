from __future__ import annotations

from scripts.reset_p4_f3_models import build_jobs


def _item(identifier: str, operation: str) -> dict:
    return {
        "item_id": identifier,
        "base_id": "base",
        "reset_type": "T1",
        "operation": operation,
        "ambiguity": "L0",
        "r_count": 1,
        "history_tokens": 8000,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "old update"},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "question"},
        ],
        "l0_update_text_private": "Use the new value.",
        "positions": {
            "setting_message_index": None,
            "update_message_index": 1,
            "probe_message_index": 3,
        },
        "setting": {
            "setting_id": "s0",
            "reset_type": "T1",
            "operation": operation,
            "ambiguity": "L0",
            "check_kind": "phrase",
            "old_value": "old",
            "new_value": "new",
        },
    }


def test_build_jobs_uses_saved_ledger_and_skips_inapplicable_explicit() -> None:
    items = [_item("changed", "revise"), _item("keep", "keep")]
    ledger = [
        {"item_id": "changed", "condition": "ledger", "messages": [{"role": "system", "content": "ledger"}]},
        {"item_id": "keep", "condition": "ledger", "messages": [{"role": "system", "content": "ledger"}]},
    ]
    jobs = build_jobs(items, ledger)
    assert [job["condition"] for job in jobs] == ["none", "explicit", "ledger", "none", "ledger"]
    assert jobs[2]["messages"][0]["content"] == "ledger"
