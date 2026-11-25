import json

import pytest

import scripts.s10_analyze_u as analysis
from scripts.s11_analyze_knowledge import fixed_names, gated_input, summarize


@pytest.fixture(autouse=True)
def fast_bootstrap(monkeypatch):
    monkeypatch.setattr(analysis, "DRAWS", 30)


def sample(count=5):
    points = []
    infos = {}
    for index in range(count):
        base = f"base-{index}"
        scores = {name: [1.0, 0.0] for name in fixed_names()}
        scores["full"] = [0.0, 1.0]
        points.append({"base_id": base, "scores": scores})
        infos[base] = {"base_id": base}
    return points, infos


def test_knowledge_report_contains_counts_pairs_controls_and_oof():
    points, infos = sample()
    result = summarize(points, infos)
    assert result["fixed_configs"]["full"]["pooled"]["errors"] == 5
    assert result["fixed_configs"]["amp|det|1.0"]["pooled"]["errors"] == 0
    assert result["fixed_configs"]["ctx|recall"]["paired_minus_full"]["mean"] == -1.0
    selected = result["selected_by_arm"]["amp|det"]
    assert selected["in_sample_is_test_set_selected"] is True
    assert selected["oof_rate"]["mean"] == 0.0
    assert selected["oof_paired_minus_full"]["mean"] == -1.0
    assert selected["folds"]["a"]["held_out_bases"] == 3
    assert selected["folds"]["b"]["held_out_bases"] == 2
    assert result["detection"]["step1"]["precision"] is None


def test_knowledge_report_rejects_missing_or_nonfinite_score():
    points, infos = sample()
    del points[0]["scores"]["ctx|recall"]
    with pytest.raises(ValueError, match="missing"):
        summarize(points, infos)
    points, infos = sample()
    points[0]["scores"]["full"][0] = float("nan")
    with pytest.raises(ValueError, match="missing"):
        summarize(points, infos)


def test_knowledge_report_requires_full_gate_and_expected_ids(tmp_path, monkeypatch):
    import scripts.s11_analyze_knowledge as module

    monkeypatch.setitem(module.HISTORIES, "lme_oracle", ("knowledge_update_oracle", "oracle", 2))
    run = tmp_path / "run"
    run.mkdir()
    rows = []
    for base in ("a", "b"):
        rows.append({"info": {"base_id": base}, "points": [{"base_id": base, "variant": "original",
                     "source": "knowledge_update_oracle", "history": "oracle", "scores": {}}]})
    (run / "lme_oracle.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    gate = tmp_path / "gate.json"
    record = {"status": "PASS", "source": "lme_oracle", "bases": 2, "fresh_checked_bases": 5,
              "fresh_max_abs": 0.0}
    gate.write_text(json.dumps(record))
    summary = {"sources": {"knowledge_update_oracle": {"effective_ids": ["a", "b"]}}}
    points, infos = gated_input(run, gate, "lme_oracle", summary)
    assert len(points) == len(infos) == 2
    record["status"] = "FAIL"
    gate.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="gate"):
        gated_input(run, gate, "lme_oracle", summary)
    record["status"] = "PASS"
    gate.write_text(json.dumps(record))
    summary["sources"]["knowledge_update_oracle"]["effective_ids"] = ["a", "missing"]
    with pytest.raises(ValueError, match="effective set"):
        gated_input(run, gate, "lme_oracle", summary)
