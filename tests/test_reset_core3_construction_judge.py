import json
from pathlib import Path

from seahaze.reset.core3_construction_judge import build_prompt, score


def fixture():
    return json.loads((Path(__file__).parent / "fixtures" / "core3_construction_judge.json").read_bytes())


def test_judge_fixture_is_real_and_balanced():
    data = fixture()
    assert len(data["positive"]) == 20 and len(data["negative"]) == 20
    assert {row["label"] for row in data["positive"]} == {"accept"}
    assert {row["label"] for row in data["negative"]} == {"reject"}
    assert sum(row["defect"] == "wrong_agreement" for row in data["negative"]) == 10
    assert sum(row["defect"] == "mention_paired" for row in data["negative"]) == 10
    assert all(row["update"].strip() and row["agreement"].strip() for row in data["positive"] + data["negative"])


def test_prompt_and_self_check_threshold():
    prompt = build_prompt("Update the name to New.", 'Call me "Old".')
    assert "Later user message: Update the name to New." in prompt
    assert "Earlier agreement: Call me \"Old\"." in prompt
    assert score([1] * 18 + [0] * 2 + [0] * 20, [1] * 20 + [0] * 20)["passed"] is True
    assert score([1] * 17 + [0] * 3 + [0] * 20, [1] * 20 + [0] * 20)["passed"] is False
    assert score([1] * 20 + [1] * 20, [1] * 20 + [0] * 20)["passed"] is False
