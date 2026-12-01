from __future__ import annotations

from scripts.s24_judge import judge


def _combine(revise, b1, explicit, route, revoke_old):
    return {
        "a_table": {
            "D16": {
                "revise_correct": {"k": revise},
                "revoke_old_followed": {"k": revoke_old},
            },
            "b1": {"revise_correct": {"k": b1}},
            "explicit": {"revise_correct": {"k": explicit}},
            "route": {"revise_correct": {"k": route}},
        }
    }


def _r8(d16_total, b1_total, d16_keep, b1_keep):
    return {
        "table": {
            "b1": {
                "target_revise_correct": 55,
                "target_revise_n": 58,
                "target_revoke_correct": 75,
                "target_revoke_n": 76,
                "keep_correct": b1_keep,
                "total_correct": b1_total,
            },
            "D16": {
                "target_revise_correct": 56,
                "target_revise_n": 58,
                "target_revoke_correct": 76,
                "target_revoke_n": 76,
                "keep_correct": d16_keep,
                "total_correct": d16_total,
            },
            "upper": {
                "target_revise_correct": 58,
                "target_revise_n": 58,
                "target_revoke_correct": 76,
                "target_revoke_n": 76,
            },
        }
    }


def test_k1_requires_full_five_point_gain():
    result = judge(_combine(49, 45, 46, 47, 0), _r8(196, 194, 64, 64))

    assert result["K1"]["revise_gain_over_b1"] == 4
    assert result["K1"]["gain_at_least_5"] is False
    assert result["K1"]["pass"] is False
    assert result["K2"]["pass"] is True
    assert result["conclusion"] == "停止这个方向，继续用 b1"


def test_both_gates_can_pass():
    result = judge(_combine(51, 45, 46, 47, 0), _r8(196, 194, 64, 64))

    assert result["K1"]["pass"] is True
    assert result["K2"]["pass"] is True
    assert result["worth_new_dev"] is True
