from scripts.reset_s4_judges import _apply_threshold, _candidate_item


def test_p5_judge_candidate_switch_includes_explicit_and_twins() -> None:
    item = {
        "operation": "revise",
        "ambiguity": "L0",
        "twin_of": "parent",
    }
    assert _candidate_item(item) is False
    assert _candidate_item(item, include_all_generated=True) is True


def test_p5_judge_threshold_is_applied() -> None:
    rows = [{"score": -1.5}, {"score": -2.5}]
    assert _apply_threshold(rows, -2.0) == [
        {"score": -1.5, "label": "yes"},
        {"score": -2.5, "label": "no"},
    ]
