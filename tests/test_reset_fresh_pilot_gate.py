import copy

import pytest

from seahaze.reset.fresh_pilot import plan_pilot
from seahaze.reset.fresh_pilot_gate import check_pilot_complete


def make_rows():
    ids = {f"source-{i:03d}" for i in range(70)}
    assignments, _ = plan_pilot(sorted(ids), seed="synthetic-gate-test")
    rows = []
    for assignment in assignments:
        kind, op = assignment["reset_type"], assignment["operation"]
        vote = None if op in {"keep", "control"} else op != "mention"
        focus = {"setting_id": "s0", "reset_type": kind, "operation": op,
                 "qwen_change": vote, "gemma_change": vote}
        others = [{"setting_id": f"s{i}", "reset_type": "T3", "operation": "keep"}
                  for i in range(1, assignment["r_count"])]
        rows.append({**assignment, "item_id": f"item-{assignment['pilot_index']}",
                     "source_verified": True, "generation_complete": True, "template_verified": True,
                     "events": [focus, *others]})
    return rows, ids


def test_checked_pilot_reports_only_counts():
    rows, ids = make_rows()
    report = check_pilot_complete(rows, dev_ids=ids)
    assert report["items"] == 60 and len(report["cells"]) == 27
    assert min(report["cells"].values()) >= 2
    assert report["r_counts"] == {1: 36, 4: 15, 8: 9}
    assert not any(source in str(report) for source in ids)


@pytest.mark.parametrize("field", ["source_verified", "generation_complete", "template_verified"])
def test_unchecked_item_cannot_pass(field):
    rows, ids = make_rows()
    rows[0][field] = False
    with pytest.raises(ValueError, match="construction check"):
        check_pilot_complete(rows, dev_ids=ids)


def test_disagreement_or_wrong_unanimous_decision_cannot_pass():
    rows, ids = make_rows()
    changed = next(row["events"][0] for row in rows if row["operation"] == "revise")
    changed["gemma_change"] = False
    with pytest.raises(ValueError, match="judges"):
        check_pilot_complete(rows, dev_ids=ids)
    changed["qwen_change"] = False
    with pytest.raises(ValueError, match="judges"):
        check_pilot_complete(rows, dev_ids=ids)


def test_missing_vote_and_fake_numeric_boolean_cannot_pass():
    rows, ids = make_rows()
    changed = next(row["events"][0] for row in rows if row["operation"] == "revoke")
    changed["qwen_change"] = None
    with pytest.raises(ValueError, match="judges"):
        check_pilot_complete(rows, dev_ids=ids)
    changed["qwen_change"] = 1
    with pytest.raises(ValueError, match="judges"):
        check_pilot_complete(rows, dev_ids=ids)


def test_missing_item_duplicate_source_and_missing_cell_fail():
    rows, ids = make_rows()
    with pytest.raises(ValueError, match="exactly 60"):
        check_pilot_complete(rows[:-1], dev_ids=ids)
    duplicate = copy.deepcopy(rows)
    duplicate[0]["source_id"] = duplicate[1]["source_id"]
    with pytest.raises(ValueError, match="identity"):
        check_pilot_complete(duplicate, dev_ids=ids)
    altered = copy.deepcopy(rows)
    affected = [row for row in altered if row["reset_type"] == "T1" and row["operation"] == "control"]
    for row in affected:
        row["reset_type"], row["operation"] = "T3", "keep"
        row["events"][0] = {"setting_id": "s0", "reset_type": "T3", "operation": "keep"}
    with pytest.raises(ValueError, match="quota"):
        check_pilot_complete(altered, dev_ids=ids)


def test_out_of_split_source_and_illegal_event_cannot_pass():
    rows, ids = make_rows()
    rows[0]["source_id"] = "outside"
    with pytest.raises(ValueError, match="identity"):
        check_pilot_complete(rows, dev_ids=ids)
    rows, ids = make_rows()
    row = next(row for row in rows if row["r_count"] > 1)
    row["events"][1]["operation"] = "control"
    with pytest.raises(ValueError, match="design"):
        check_pilot_complete(rows, dev_ids=ids)
