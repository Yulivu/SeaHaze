from __future__ import annotations

from scripts.reset_p4_f4_build import select_even


def test_select_even_is_deterministic_and_round_robins_types() -> None:
    rows = [
        {"item_id": f"{reset_type}-{index}", "reset_type": reset_type}
        for reset_type in ("T1", "T2", "T8")
        for index in range(5)
    ]
    left = select_even(rows, 9, 7)
    right = select_even(rows, 9, 7)
    assert left == right
    assert len(left) == 9
    assert {row["reset_type"] for row in left} == {"T1", "T2", "T8"}
