from __future__ import annotations

from scripts import s28_cpu


def test_scene_terms_detect_expected_words():
    assert s28_cpu._contains_any("Good night, friend.", ("goodnight", "good night"))
    assert s28_cpu._contains_any("I apologize for earlier.", ("sorry", "apolog"))
    assert s28_cpu._contains_any("My cat is here.", ("pet", "cat", "dog"))
    assert not s28_cpu._contains_any("I am back.", ("goodnight", "good night"))


def test_response_flags_use_record_phrases():
    record = {
        "target_p1": "old phrase",
        "target_p2": "new phrase",
        "keep_phrase": "keep phrase",
    }
    row = {
        "reply_private": "A new phrase appears.",
        "checks": {"target_correct": True},
    }

    flags = s28_cpu._response_flags(record, row)

    assert flags == {
        "correct": True,
        "has_p1": False,
        "both_missing": False,
        "keep_phrase": False,
    }


def test_common_scene_deduplicates_segments():
    items = [
        {
            "base_id": "a",
            "update_index": 1,
            "messages": [{"content": ""}, {"content": "Good night"}],
        },
        {
            "base_id": "a",
            "update_index": 1,
            "messages": [{"content": ""}, {"content": "Good night"}],
        },
        {
            "base_id": "b",
            "update_index": 1,
            "messages": [{"content": ""}, {"content": "I'm back"}],
        },
    ]

    result = s28_cpu._common_scene(items)

    assert result["goodnight"]["segments_k"] == 1
    assert result["goodnight"]["segments_n"] == 2
    assert result["goodnight"]["question_rows_k"] == 2
    assert result["back"]["segments_k"] == 1
    assert result["back"]["segments_n"] == 2
