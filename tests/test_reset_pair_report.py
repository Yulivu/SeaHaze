from scripts.reset_pair_report import crossfit, split_bases, threshold_for


def row(base, operation, score, correct=True):
    return {"base_id": base, "operation": operation, "r_count": 1, "focus_pair": [1, 2],
            "best": {"old_index": 1 if correct else 0, "update_index": 2, "change_probability": score}}


def test_threshold_balanced_and_conservative_tie():
    rows = [row("a", "revoke", .8), row("b", "mention", .3)]
    assert threshold_for(rows) == .8


def test_crossfit_keeps_each_base_in_one_fold():
    rows = []
    for i in range(20):
        rows.extend([row(str(i), "revise", .8), row(str(i), "mention", .2)])
    result = crossfit(rows)
    assert len(set(split_bases(rows).values())) == 2
    assert all(a["fold"] == b["fold"] for a, b in zip(rows[::2], rows[1::2], strict=True))
    assert result["all"]["all"]["top1"] == 20
    assert result["all"]["all"]["mention_false"] == 0
