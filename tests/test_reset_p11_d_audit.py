import pytest

from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from seahaze.reset.p11_d_audit import agreement, blind_jobs, expected_requirement, select


def record(kind, operation, index):
    item = {
        "item_id": f"{kind}-{operation}-{index}", "reset_type": kind, "operation": operation,
        "setting": {"old_value": "old", "new_value": "new"},
        "positions": {"setting_message_index": 0, "update_message_index": 2},
        "messages": [{"role": "user", "content": "original"}, {"role": "assistant", "content": "ok"},
                     {"role": "user", "content": "update"}, {"role": "assistant", "content": "ok"},
                     {"role": "user", "content": "question"}],
    }
    return {"sample_id": item["item_id"], "item": item, "model": "one" if kind == "T1" else "two",
            "condition": "none" if kind == "T1" else "latest",
            "reply_private": "reply", "expected_requirement_private": "the updated requirement",
            "program_score_private": "MUST_NOT_APPEAR"}


def test_full_matrix_and_missing_cell_are_never_conflated():
    records = [record(kind, operation, 0) for kind, operations in P7_ALLOWED_OPERATIONS.items()
               for operation in operations]
    chosen, summary = select(records, per_cell=1, minimum=27)
    assert len(chosen) == 27 and summary["complete"] and not summary["shortfalls"]
    assert not select([{**r, "model": "only-one"} for r in records], per_cell=1, minimum=27)[1]["complete"]
    chosen, summary = select([r for r in records if (r["item"]["reset_type"], r["item"]["operation"])
                              != ("T6", "mention")], per_cell=1, minimum=26)
    assert len(chosen) == 26 and summary["shortfalls"] == {"T6|mention": 1}
    assert not summary["complete"]


def test_bad_revisions_and_copied_replies_cannot_fake_coverage():
    original = record("T5", "revise", 0)
    duplicate = {**original, "sample_id": "duplicate", "condition": "latest"}
    same = record("T5", "revise", 1)
    same["item"]["setting"]["new_value"] = "old"
    chosen, summary = select([original, duplicate, same], per_cell=1, minimum=1)
    assert len(chosen) == 1
    assert summary["excluded"] == {"revision_not_distinct": 1, "same_item_same_reply": 1}
    with pytest.raises(ValueError, match="duplicate"):
        select([original, original], per_cell=1, minimum=1)


def test_judges_are_blind_and_agreement_does_not_adjudicate():
    records = [record("T1", "revise", 0), record("T1", "keep", 1)]
    jobs = blind_jobs(records)
    assert all("MUST_NOT_APPEAR" not in str(job) for job in jobs)
    ids = [job["job_id"] for job in jobs]
    summary = agreement(records, jobs, {ids[0]: True, ids[1]: False},
                        {ids[0]: True, ids[1]: None}, {ids[0]: False, ids[1]: None})
    assert summary["all"]["n"] == 2
    assert summary["all"]["first_matches"] == 1
    assert summary["all"]["both_agree"] == 0
    assert summary["all"]["unadjudicated_disagreements"] == 1
    with pytest.raises(ValueError, match="coverage"):
        agreement(records, jobs, {}, {}, {})
    records[0]["item"]["positions"]["update_message_index"] = 4
    with pytest.raises(ValueError, match="position"):
        blind_jobs(records)


@pytest.mark.parametrize("operation", ["keep", "mention", "revoke", "revise", "control"])
def test_expected_requirement_is_item_derived_not_program_score(operation):
    r = record("T1", operation, 0)
    r["item"]["setting"].update(operation=operation, check_kind="phrase", control_value="control")
    expected = expected_requirement(r["item"])
    assert "MUST_NOT_APPEAR" not in expected
    assert '"control"' in expected if operation == "control" else '"old"' in expected
    assert ('"new"' in expected) == (operation == "revise")
    if operation in {"revoke", "revise", "control"}:
        assert "false" in expected


def test_expected_requirement_rejects_same_values_and_unknown_language():
    r = record("T5", "revise", 0)
    r["item"]["setting"].update(operation="revise", check_kind="language", old_value="en", new_value="en")
    with pytest.raises(ValueError, match="not distinct"):
        expected_requirement(r["item"])
    r["item"]["setting"]["new_value"] = "xx"
    with pytest.raises(ValueError, match="language"):
        expected_requirement(r["item"])


@pytest.mark.parametrize(("kind", "check", "value", "expected"), [
    ("T2", "name", "friend", "separate word"),
    ("T3", "start", "hello", "starts with"),
    ("T4", "lowercase", "lowercase", "no uppercase"),
    ("T5", "language", "fr", "French"),
    ("T6", "max_words", "40", "at most 40 words"),
    ("T8", "value", "old fact", "contains"),
])
def test_expected_requirement_covers_supported_item_kinds(kind, check, value, expected):
    item = record(kind, "keep", 0)["item"]
    item["setting"].update(operation="keep", check_kind=check, old_value=value)
    assert expected in expected_requirement(item)
