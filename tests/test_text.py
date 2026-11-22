from seahaze.data import classify_time
from seahaze.text import answers_distinct, jaccard, normalize_answer


def test_normalization_and_distinctness():
    assert normalize_answer("The Café!") == "the café"
    assert answers_distinct("Seattle", "Boston")
    assert not answers_distinct("New York", "New York City")


def test_jaccard_leak_filter():
    assert jaccard("where is the user now", "where is the user now?") >= 0.5
    assert jaccard("alpha beta", "gamma delta") < 0.5


def test_time_classification():
    assert classify_time("late night") == "night"
    assert classify_time("after breakfast") == "morning"
    assert classify_time("morning and night") is None
