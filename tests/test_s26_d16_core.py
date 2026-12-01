from __future__ import annotations

from scripts.s26_d16_core import pick_winner, remind_all, variant_links
from scripts.s26_d16_generate import _descriptor


def _rule(index):
    return {
        "rule_index": index,
        "update_index": index + 10,
        "action": [index],
        "msg": [index],
        "update": [index + 10],
    }


def test_pick_winner_breaks_ties_toward_first_rule():
    assert pick_winner([1.0, 1.0, 0.0]) == 0
    assert pick_winner([0.0, 2.0, 1.0]) == 1


def test_four_variant_fallback_shapes():
    rules = [_rule(1), _rule(2)]
    d_values = [0.0, 0.1]
    theta2 = 0.05
    d16, winner = variant_links(rules, d_values, "D16", theta2, device="cpu")
    d16n, _ = variant_links(rules, d_values, "D16n", theta2, device="cpu")
    low, _ = variant_links(rules, d_values, "D16-low", theta2, device="cpu")
    low_n, low_n_winner = variant_links(rules, d_values, "D16n-low", theta2, device="cpu")
    assert winner is None
    assert [float(link["g"]) for link in d16] == [1.0, 1.0]
    assert d16n == []
    assert [float(link["g"]) for link in low] == [1.0, 16.0]
    assert [float(link["g"]) for link in low_n] == [16.0]
    assert low_n_winner == 1


def test_reminder_contains_each_pair_once():
    text = remind_all("question", [("old-a", "new-a"), ("old-b", "new-b")])
    assert text.startswith("question\n\n(OOC reminder")
    assert text.count("Earlier message 1: old-a") == 1
    assert text.count("Later message 2: new-b") == 1


def test_descriptors_align_no_fire_variants_with_baselines():
    rules = [_rule(1), _rule(2)]
    assert _descriptor(rules, [0.1, 0.0], "D16", 0.05) == ("b1",)
    assert _descriptor(rules, [0.1, 0.0], "D16n", 0.05) == ("none",)
    assert _descriptor(rules, [0.1, 0.0], "D16n-low", 0.05) == ("L16", "none")
