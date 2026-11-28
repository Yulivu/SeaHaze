from __future__ import annotations

from scripts import s20_common
from scripts import s20_lookback_preferences as preferences


def test_no_rule_removes_rule_and_following_ack():
    trial = {
        "target_index": 1,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "rule"},
            {"role": "assistant", "content": s20_common.OOC_ACK},
            {"role": "user", "content": "evaluation"},
        ],
    }

    messages = preferences._without_rule(trial)

    assert messages == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "evaluation"},
    ]


def test_preference_schedule_has_560_logical_rows():
    trials = (
        [
            {
                "item_id": f"L-keep-{index}",
                "family": "L",
                "group": "keep",
                "base_id": f"b{index}",
            }
            for index in range(40)
        ]
        + [
            {
                "item_id": f"L-revoke-{index}",
                "family": "L",
                "group": "revoke",
                "base_id": f"b{index}",
            }
            for index in range(40)
        ]
        + [
            {
                "item_id": f"{family}-{group}-{index}",
                "family": family,
                "group": group,
                "base_id": f"b{index}",
            }
            for family, group in (
                ("F", "keep"),
                ("F", "revoke"),
                ("F", "revise"),
                ("L", "keep"),
                ("L", "revoke"),
            )
            for index in range(40)
        ]
    )
    # The production builder returns exactly the 200 unique trials listed in
    # s20_common; keep this schedule test compact by using a subset-safe map.
    trials = trials[-200:]
    detections = {
        trial["item_id"]: {"detections_private": [{"target_index": 1}]}
        for trial in trials
    }

    jobs = preferences._schedule(trials, detections)

    assert len(jobs) == 560
    assert sum(job["condition"] == "no-rule" for job in jobs) == 160
