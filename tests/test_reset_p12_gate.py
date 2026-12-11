import pytest

from seahaze.reset.p12_gate import require_three_passing_selfchecks


def passed():
    return {"selfcheck": {"judges": {name: {"judged": 100, "correct": 95}
                                    for name in ("qwen", "gemma", "llama")}}}


def test_filter_requires_all_three_independent_full_selfchecks():
    require_three_passing_selfchecks(passed())
    for family in ("qwen", "gemma", "llama"):
        for field, value in (("judged", 15), ("correct", 94), ("correct", True), ("correct", 101)):
            report = passed()
            report["selfcheck"]["judges"][family][field] = value
            with pytest.raises(ValueError, match="self-check gate"):
                require_three_passing_selfchecks(report)
    with pytest.raises(ValueError, match="self-check gate"):
        require_three_passing_selfchecks({})
