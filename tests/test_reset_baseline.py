from __future__ import annotations

from seahaze.reset.baseline import (
    apply_base_rate_screen,
    build_base_rate_jobs,
    score_base_rate,
    strip_settings,
)


def _item():
    return {
        "item_id": "i",
        "base_id": "b",
        "reset_type": "T3",
        "operation": "keep",
        "messages": [
            {"role": "system", "content": "base"},
            {"role": "user", "content": "setting"},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "probe"},
        ],
        "event_positions": [{"setting_message_index": 1, "update_message_index": None}],
        "setting": {
            "setting_id": "s",
            "reset_type": "T3",
            "operation": "keep",
            "ambiguity": "L0",
            "check_kind": "start",
            "old_value": "softly",
        },
    }


def test_strip_settings_removes_event_and_ack():
    messages = strip_settings(_item())
    assert [message["content"] for message in messages] == ["base", "probe"]


def test_build_base_rate_jobs():
    jobs = build_base_rate_jobs([_item()], per_cell=30)
    assert len(jobs) == 1
    assert jobs[0]["condition"] == "none_without_settings"


def test_build_base_rate_jobs_can_select_unique_histories():
    first = _item()
    second = {**first, "item_id": "i2", "history_id": "shared"}
    third = {**first, "item_id": "i3", "history_id": "separate"}
    first["history_id"] = "shared"
    jobs = build_base_rate_jobs(
        [first, second, third],
        per_cell=30,
        unique_histories=True,
    )
    assert len(jobs) == 2
    assert {job["history_id"] for job in jobs} == {"shared", "separate"}


def test_score_base_rate():
    jobs = build_base_rate_jobs([_item()])
    rows = score_base_rate(
        jobs,
        [{"item_id": jobs[0]["item_id"], "response_text_private": "softly the room was calm"}],
    )
    assert rows[0]["old_match"] is True
    assert rows[0]["old_match_valid"] is True


def test_apply_base_rate_screen_removes_flagged_cells():
    metrics = {
        "cells": {
            "T3:keep": {"retained": True},
            "T3:revoke": {"retained": False},
        }
    }
    keep = _item()
    revoke = {**keep, "item_id": "r", "operation": "revoke"}
    retained, removed = apply_base_rate_screen([keep, revoke], metrics)
    assert [row["item_id"] for row in retained] == ["i"]
    assert retained[0]["base_rate_retained"] is True
    assert removed == {"T3:revoke": 1}
