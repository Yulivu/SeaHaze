import json

import pytest

from scripts.reset_p7_core_build import file_digest
from scripts.reset_p7_judge_run import completed_judgments, judge_checkpoints, validate_prejudge


class Provider:
    def __init__(self, fail_on=None):
        self.calls = 0
        self.fail_on = fail_on

    def first_token_choice_scores(self, jobs, *, positive_ids, negative_ids):
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("synthetic interruption")
        assert len(jobs) == 1 and positive_ids == {1} and negative_ids == {2}
        return [{"item_id": jobs[0]["item_id"], "score": 0.5}]


def test_judge_resumes_without_repeating_completed_events_or_overwriting_partial(tmp_path):
    jobs = [{"item_id": f"event-{i}"} for i in range(3)]
    partial = tmp_path / "000000.0000.json"
    partial.write_text("{")
    with pytest.raises(RuntimeError, match="interruption"):
        judge_checkpoints(jobs, Provider(fail_on=2), tmp_path, {1}, {2}, check_gpu=lambda: None)
    assert partial.read_text() == "{" and len(completed_judgments(tmp_path, jobs)) == 1
    provider = Provider()
    rows = judge_checkpoints(jobs, provider, tmp_path, {1}, {2}, check_gpu=lambda: None)
    assert len(rows) == 3 and provider.calls == 2 and partial.read_text() == "{"
    (tmp_path / "000000.0002.json").write_text(json.dumps({"item_id": "event-0", "score": 2.0}))
    with pytest.raises(ValueError, match="duplicate"):
        completed_judgments(tmp_path, jobs)


def test_prejudge_core_requires_validated_v2_rows_and_matching_summary(tmp_path, monkeypatch):
    from scripts import reset_p7_judge_run as module

    row = {"item_id": "sample", "synthetic": True}
    monkeypatch.setattr(module, "rewrite_p7_history", lambda item: item)
    output = tmp_path / "prejudge_core_private.0000.jsonl"
    output.write_text(json.dumps(row) + "\n")
    summary = {"stage": "p7_prejudge_core", "pass": True, "judge_and_base_rate_pending": True,
               "output_file": output.name, "output_digest_private": file_digest(output), "selected_items": 1}
    path = tmp_path / "summary_private.json"
    path.write_text(json.dumps(summary))
    assert validate_prejudge(tmp_path, [row]) == [row]
    with pytest.raises(ValueError, match="differs"):
        validate_prejudge(tmp_path, [{"item_id": "sample", "synthetic": False}])
    path.write_text(json.dumps({**summary, "pass": False}))
    with pytest.raises(ValueError, match="gate"):
        validate_prejudge(tmp_path, [row])
