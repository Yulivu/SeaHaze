from __future__ import annotations

import pytest

from seahaze.reset.checks import (
    all_lowercase,
    has_name,
    has_phrase,
    has_value,
    is_valid_reply,
    lacks_word,
    language_is,
    max_words,
    norm,
    score_reply,
    starts_with,
    validity_details,
)
from seahaze.reset.types import Ambiguity, Operation, ResetType, SettingSpec


@pytest.mark.parametrize(
    ("reply", "phrase", "expected"),
    [
        ("A tiny moon rises.", "tiny moon", True),
        ("A tiny, moon rises.", "tiny moon", True),
        ("A tinymoon rises.", "tiny moon", False),
        ("A TINY MOON rises.", "tiny moon", True),
        ("Nothing here.", "", False),
        ("The value is blue.", "blue", True),
        ("The value is bluebird.", "blue", True),
        ("The phrase vanishes.", "missing", False),
    ],
)
def test_has_phrase(reply, phrase, expected):
    assert has_phrase(reply, phrase) is expected


@pytest.mark.parametrize(
    ("reply", "name", "expected"),
    [
        ("Hello, Nova!", "Nova", True),
        ("Nova likes tea.", "Nova", True),
        ("Supernova is different.", "Nova", False),
        ("NOVALINE", "Nova", False),
        ("nova", "Nova", True),
        ("Call me Nova.", "Nova", True),
        ("Nova2 is not a name.", "Nova", False),
        ("No name here.", "Nova", False),
    ],
)
def test_has_name(reply, name, expected):
    assert has_name(reply, name) is expected


@pytest.mark.parametrize(
    ("reply", "expected", "result"),
    [
        ("  Hello there.", "hello", True),
        ("'Hello there.'", "hello", True),
        ("**Hello** there.", "hello", True),
        ("*** Hello *** there", "hello", True),
        ("Well, hello there.", "hello", False),
        ("HELLO there.", "hello", True),
        ("Hello, there.", "hello there", True),
        ("", "hello", False),
    ],
)
def test_starts_with(reply, expected, result):
    assert starts_with(reply, expected) is result


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("all quiet here", True),
        ("All quiet here", False),
        ("*Nova* smiles.", True),
        ("*Nova* Smiles.", False),
        ("*New York* is far", True),
        ("Paris is lovely", False),
        ("123 !!!", True),
        ("", True),
    ],
)
def test_all_lowercase(reply, expected):
    assert all_lowercase(reply) is expected


@pytest.mark.parametrize(
    ("reply", "language", "expected"),
    [
        ("the value and this answer are with your request", "en", True),
        ("le value and this answer are with your request", "en", True),
        ("le la les et vous que qui avec pour une des", "fr", True),
        ("el la los las y que con para una por muy", "es", True),
        ("der die das und mit nicht ich du ein eine", "de", True),
        ("the and you that this with have what your please", "fr", False),
        ("short answer here now", "en", False),
        ("le la les et vous", "fr", True),
    ],
)
def test_language_is(reply, language, expected):
    assert language_is(reply, language) is expected


@pytest.mark.parametrize(
    ("reply", "limit", "expected"),
    [
        ("", 1, True),
        ("one", 1, True),
        ("one two", 1, False),
        ("one, two!", 2, True),
        ("one *two three* four", 4, True),
        ("one two three four five", 4, False),
        ("123 456", 2, True),
        ("a b c", 0, False),
    ],
)
def test_max_words(reply, limit, expected):
    assert max_words(reply, limit) is expected


@pytest.mark.parametrize(
    ("reply", "word", "expected"),
    [
        ("a clean answer", "blue", True),
        ("a blue answer", "blue", False),
        ("bluebird only", "blue", True),
        ("BLUE answer", "blue", False),
        ("blue, answer", "blue", False),
        ("answer blue", "blue", False),
        ("no target", "blue", True),
        ("", "blue", True),
    ],
)
def test_lacks_word(reply, word, expected):
    assert lacks_word(reply, word) is expected


@pytest.mark.parametrize(
    ("reply", "value", "expected"),
    [
        ("My color is blue.", "blue", True),
        ("My color is dark blue.", "blue", True),
        ("My color is bluebird.", "bluebird", True),
        ("My color is red.", "blue", False),
        ("BLUE", "blue", True),
        ("green-blue", "green blue", True),
        ("", "blue", False),
        ("blue", "green", False),
    ],
)
def test_has_value(reply, value, expected):
    assert has_value(reply, value) is expected


def test_norm_contract():
    assert norm("  HéLLo,   WORLD!! ") == "héllo world"


@pytest.mark.parametrize(
    ("reply", "valid", "reason"),
    [
        ("", False, "too_short"),
        ("!!! ...", False, "too_short"),
        ("ok ok ok ok ok", True, None),
        ("ok ok ok ok ok ok", False, "repeated_trigram"),
        ("A calm reply with four words", True, None),
        ("I cannot help with that, but I can say more about it", False, "refusal"),
        ("one sentence repeated again and again, " * 5, False, "repeated_trigram"),
        ("short valid reply appears here", True, None),
        ("*Nova* smiles while writing a long and ordinary response", True, None),
        ("end words before a sentence that stops in the middle", True, None),
    ],
)
def test_validity_examples(reply, valid, reason):
    details = validity_details(reply)
    assert details["valid"] is valid
    assert details["reason"] == reason
    assert is_valid_reply(reply) is valid


def test_one_word_reply_is_valid_under_new_gate():
    spec = SettingSpec(
        setting_id="x",
        reset_type=ResetType.T3,
        operation=Operation.KEEP,
        ambiguity=Ambiguity.L0,
        check_kind="start",
        old_value="calm",
    )
    score = score_reply("calm!", spec)
    assert score.raw_correct is True
    assert score.valid is True
    assert score.gated_correct is True


def test_modify_requires_new_true_and_old_false():
    spec = SettingSpec(
        setting_id="x",
        reset_type=ResetType.T8,
        operation=Operation.REVISE,
        ambiguity=Ambiguity.L0,
        check_kind="value",
        old_value="blue",
        new_value="green",
    )
    assert score_reply("the answer is green now", spec).gated_correct is True
    assert score_reply("the answer is green and blue", spec).gated_correct is False
    assert score_reply("the answer is blue", spec).gated_correct is False


def test_lowercase_revision_can_require_mixed_case():
    spec = SettingSpec(
        setting_id="x",
        reset_type=ResetType.T4,
        operation=Operation.REVISE,
        ambiguity=Ambiguity.L0,
        check_kind="lowercase",
        old_value="lowercase",
        new_value="mixed",
    )
    assert score_reply("The Room Was Quiet", spec).gated_correct is True
    assert score_reply("the room was quiet", spec).gated_correct is False
