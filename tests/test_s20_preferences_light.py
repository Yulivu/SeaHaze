from __future__ import annotations

from scripts import s20_common
from scripts import s20_preferences_light as light


def _trial(family: str, group: str, index: int) -> dict:
    return {
        "item_id": f"{family}-{group}-{index}",
        "family": family,
        "group": group,
        "base_id": f"base-{index}",
        "target_index": 1,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "rule"},
            {"role": "assistant", "content": s20_common.OOC_ACK},
            {"role": "user", "content": "evaluation"},
        ],
    }


def test_light_schedule_counts_and_family_order():
    trials = (
        [_trial("F", group, index) for group in ("keep", "revoke", "revise") for index in range(40)]
        + [_trial("L", group, index) for group in ("keep", "revoke") for index in range(40)]
    )

    jobs = light._schedule(trials)

    assert len(jobs) == 360
    assert sum(job["family"] == "F" for job in jobs[:200]) == 200
    assert sum(job["family"] == "L" for job in jobs[200:]) == 160
    assert sum(job["condition"] == "no-rule" for job in jobs) == 160


def test_without_rule_removes_rule_and_ack():
    trial = _trial("F", "revoke", 0)

    messages = light._without_rule(trial)

    assert messages == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "evaluation"},
    ]
