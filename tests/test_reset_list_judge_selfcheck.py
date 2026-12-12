import json
from pathlib import Path


def test_selfcheck_fixture_shape():
    data = json.loads((Path(__file__).parent / "fixtures" / "list_judge_selfcheck.json").read_bytes())
    assert len(data["revoke20"]) == 20 and len(data["revise16"]) == 16 and len(data["mention10"]) == 10
    rev = data["revoke20"]
    for row in rev:
        assert 0 <= row["expected"] <= len(row["rules"])
        if row["sample_no"] in (8, 13, 15, 16):
            assert row["expected"] == row["gold_index"]
        else:
            assert row["expected"] == 0
    assert all(row["expected"] == row["gold_index"] for row in data["revise16"])
    assert all(row["expected"] == 0 for row in data["mention10"])
    assert all(row["rules"] and row["update"].strip() for row in rev + data["revise16"] + data["mention10"])
