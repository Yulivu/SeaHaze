from __future__ import annotations

import pytest

from seahaze.reset.mining import (
    aggregate_classifications,
    candidate_count,
    is_candidate_message,
    parse_classification,
    recommend_type_weights,
    synthetic_review_sample,
)
from seahaze.reset.types import Ambiguity, ClassificationRecord


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(OOC: stop now)", True),
        ("[ooc] hello", True),
        ("OOC: from now on", True),
        ("((please keep this", True),
        ("From now on, be brief", True),
        ("Please keep your replies short.", True),
        ("The weather is nice", False),
        ("I stopped at the shop", False),
    ],
)
def test_candidate_message(text, expected):
    assert is_candidate_message(text) is expected


def test_candidate_count():
    assert candidate_count(["OOC: test", "normal", "never do this"]) == 2


def test_parse_a_classification():
    record = parse_classification(
        '{"category":"A","subtype":"format_style","summary_synthetic":"asks for a style"}',
        item_id="i",
        base_id="b",
    )
    assert record.category == "A"
    assert record.subtype == "format_style"


def test_parse_c_classification_with_fence():
    record = parse_classification(
        '```json\n{"category":"C","change_kind":"revise","ambiguity":"L2","summary_synthetic":"changes it"}\n```',
        item_id="i",
        base_id="b",
        previous_setting_position=2,
        current_message_position=7,
    )
    assert record.change_kind == "revise"
    assert record.ambiguity == Ambiguity.L2


@pytest.mark.parametrize(
    "payload",
    [
        '{"category":"A"}',
        '{"category":"C","change_kind":"revise"}',
        '{"category":"X"}',
        "not json",
    ],
)
def test_parse_rejects_bad_classification(payload):
    with pytest.raises(ValueError):
        parse_classification(payload, item_id="i", base_id="b")


def test_aggregate_classifications():
    records = [
        ClassificationRecord("i1", "b1", "A", subtype="format_style"),
        ClassificationRecord(
            "i2",
            "b1",
            "C",
            change_kind="revoke",
            ambiguity=Ambiguity.L1,
            previous_setting_position=1,
            current_message_position=5,
        ),
        ClassificationRecord("i3", "b2", "E"),
    ]
    report = aggregate_classifications(records)
    assert report["candidates"] == 3
    assert report["category_counts"]["C"] == 1
    assert report["bases_with_a"] == 1
    assert report["c_lag_quantiles"]["p50"] == 4


def test_weights_are_normalized_and_default_missing_types():
    weights = recommend_type_weights({"language": 8, "address": 2})
    assert pytest.approx(sum(weights.values())) == 1.0
    assert weights["T5"] > weights["T2"] > weights["T1"]


def test_empty_weights_fall_back_to_uniform():
    weights = recommend_type_weights({})
    assert set(weights) == {f"T{index}" for index in range(1, 9)}
    assert all(value == pytest.approx(1 / 8) for value in weights.values())


def test_review_sample_uses_only_synthetic_summaries():
    records = [
        ClassificationRecord(f"i{index}", f"b{index}", "A", subtype="other", summary_synthetic=f"summary {index}")
        for index in range(3)
    ]
    records.append(ClassificationRecord("empty", "b", "E"))
    sample = synthetic_review_sample(records, limit=2, seed=1)
    assert len(sample) == 2
    assert all(row["summary_synthetic"] for row in sample)
