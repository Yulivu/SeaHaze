from __future__ import annotations

from scripts.s27_select import _method_pairs, fixed_parse


def test_fixed_parse_skips_empty_think_and_symbols():
    assert fixed_parse("<think>\n</think> yes") is True
    assert fixed_parse("** Yes, it changed.") is True
    assert fixed_parse("<think>\n</think> no") is False
    assert fixed_parse("") is False
    assert fixed_parse(None) is None


def test_method_pairs_original_fixed_and_score():
    rows = {
        ("a", 1, 4): {
            "item_id": "a",
            "target_index": 1,
            "update_index": 4,
            "first_token_class": "yes",
            "s": 3.0,
        },
        ("b", 2, 5): {
            "item_id": "b",
            "target_index": 2,
            "update_index": 5,
            "first_token_class": "no",
            "s": 1.0,
        },
    }
    decisions = {("a", 1, 4): False, ("b", 2, 5): True}
    generated = {
        ("a", 1, 4): {"generated_text_private": "<think></think> yes"},
        ("b", 2, 5): {"generated_text_private": "no"},
    }
    assert _method_pairs(rows, decisions, generated, "original", None) == {
        "b": {(2, 5)}
    }
    assert _method_pairs(rows, decisions, generated, "fixed", None) == {
        "a": {(1, 4)}
    }
    assert _method_pairs(rows, decisions, generated, "score", 2.0) == {
        "a": {(1, 4)}
    }
