import json
from pathlib import Path


def test_judge_fixture_has_twenty_balanced_examples():
    data = json.loads((Path(__file__).parent / "fixtures" / "core3_construction_judge.json").read_bytes())
    assert len(data["positive"]) == 20 and len(data["negative"]) == 20
    assert {row["label"] for row in data["positive"]} == {"accept"}
    assert {row["label"] for row in data["negative"]} == {"reject"}
    assert len({row["id"] for row in data["positive"] + data["negative"]}) == 40
