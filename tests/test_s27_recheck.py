from __future__ import annotations

from scripts import s27_recheck


class _Tokenizer:
    def __call__(self, text, add_special_tokens=False):
        del add_special_tokens
        return {"input_ids": [1 if text.strip().lower() == "yes" else 2]}


def test_first_token_ids_deduplicate_variants():
    yes_ids, no_ids, overlap = s27_recheck._first_token_ids(_Tokenizer())
    assert yes_ids == {1}
    assert no_ids == {2}
    assert overlap == set()


def test_quantiles_handle_empty_and_single_values():
    assert s27_recheck._quantiles([]) == {}
    assert s27_recheck._quantiles([3.0]) == {
        "median": 3.0,
        "p10": 3.0,
        "p90": 3.0,
        "p99": 3.0,
        "max": 3.0,
    }
