from __future__ import annotations

from scripts import s21_ds


class _Tokenizer:
    def __call__(self, text, add_special_tokens=False):
        values = {text.casefold().strip(): 1 if text.strip().casefold() == "yes" else 2}
        return type("Encoded", (), {"input_ids": [values[text.casefold().strip()]]})()


def test_yes_no_ids_include_case_and_leading_space_variants():
    yes, no = s21_ds._yes_no_ids(_Tokenizer())
    assert yes == {1}
    assert no == {2}


def test_choose_threshold_enforces_mention_and_keep_caps():
    rows = [
        {"pair_id": "k1", "item_id": "k1", "base_id": "k1", "group": "keep", "kind": "other", "x": 0.0},
        {"pair_id": "k2", "item_id": "k2", "base_id": "k2", "group": "keep", "kind": "other", "x": 0.0},
    ]
    rows.extend(
        {
            "pair_id": f"m{index}",
            "item_id": f"h{index}",
            "base_id": f"h{index}",
            "group": "hardneg",
            "kind": "mention",
            "x": 5.0 if index == 0 else 1.0,
        }
        for index in range(10)
    )

    assert s21_ds.choose_threshold(rows, "x") == 5.0


def test_fold_evaluation_is_deterministic():
    rows = []
    for index in range(8):
        rows.append(
            {
                "pair_id": f"p{index}",
                "item_id": f"r{index}",
                "base_id": f"r{index}",
                "group": "revoke",
                "kind": "positive",
                "x": 10.0 - index,
            }
        )
    for index in range(4):
        rows.append(
            {
                "pair_id": f"m{index}",
                "item_id": f"h{index}",
                "base_id": f"h{index}",
                "group": "hardneg",
                "kind": "mention",
                "x": 0.0,
            }
        )
        rows.append(
            {
                "pair_id": f"k{index}",
                "item_id": f"k{index}",
                "base_id": f"k{index}",
                "group": "keep",
                "kind": "other",
                "x": 0.0,
            }
        )

    first = s21_ds._evaluate_folds(rows, "x")
    second = s21_ds._evaluate_folds(rows, "x")

    assert first == second
