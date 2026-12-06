from __future__ import annotations

from seahaze.reset.dialogues import dialogue_eligible, history_bucket, median_length, non_ascii_ratio


def test_median_length():
    assert median_length(["a", "abc", "abcde"]) == 3
    assert median_length([]) == 0


def test_non_ascii_ratio():
    assert non_ascii_ratio("abcd") == 0
    assert non_ascii_ratio("abé") == 1 / 3
    assert non_ascii_ratio("") == 0


def test_history_buckets():
    assert history_bucket(8000) == "8K"
    assert history_bucket(8001) == "16K"
    assert history_bucket(16001) == "32K"


def test_dialogue_eligible_boundaries():
    kwargs = dict(
        message_count=30,
        rendered_tokens=3000,
        non_ascii_fraction=0.01,
        assistant_median=80,
        user_median=20,
        minors=False,
        adult=False,
    )
    assert dialogue_eligible(**kwargs)
    assert not dialogue_eligible(**{**kwargs, "message_count": 29})
    assert not dialogue_eligible(**{**kwargs, "rendered_tokens": 2999})
    assert not dialogue_eligible(**{**kwargs, "non_ascii_fraction": 0.05})
    assert not dialogue_eligible(**{**kwargs, "minors": True})
    assert not dialogue_eligible(**{**kwargs, "adult": True})
