import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from scripts import reset_dev_repair_partial_judge as runner


def inputs():
    setting = {"operation": "revise", "reset_type": "T2", "ambiguity": "L1", "old_value": "old",
               "new_value": "new"}
    requests = [{"request_id": f"job-{i}", "key_private": ["history", str(i)],
                 "item_private": {"setting": copy.deepcopy(setting)}} for i in range(3)]
    reps = {tuple(request["key_private"]): {"item": {"setting": copy.deepcopy(setting), "reset_type": "T2",
             "operation": "revise", "positions": {"setting_message_index": 0},
             "messages": [{"role": "user", "content": "original instruction"}]}} for request in requests}
    rows = [{(0, 0): {"failure_reason": None, "text_private": "new"},
             (1, 0): {"failure_reason": "old_present", "text_private": "bad"}},
            {(0, 0): {"failure_reason": None, "text_private": "new"}}]
    return requests, reps, rows


def test_selects_only_successes_and_hides_labels_in_prompt():
    requests, reps, rows = inputs()
    jobs = runner.make_jobs(requests, reps, rows, expected=2)
    assert [job["item_id"] for job in jobs] == ["job-0", "job-1"]
    assert all(job["operation"] == "revise" for job in jobs)
    assert all("revise" not in str(job["messages"]) for job in jobs)
    assert all("original instruction" in str(job["messages"]) for job in jobs)


def test_subset_and_focus_are_fail_closed():
    requests, reps, rows = inputs()
    with pytest.raises(ValueError, match="subset"):
        runner.make_jobs(requests, reps, rows, expected=3)
    reps[("history", "0")]["item"]["setting"]["new_value"] = "wrong"
    with pytest.raises(ValueError, match="metadata"):
        runner.make_jobs(requests, reps, rows, expected=2)


def test_duplicate_successes_or_unresolved_original_setting_fail_closed():
    requests, reps, rows = inputs()
    rows[0][0, 1] = {"failure_reason": None, "text_private": "new"}
    with pytest.raises(ValueError, match="not unique"):
        runner.make_jobs(requests, reps, rows, expected=2)
    requests, reps, rows = inputs()
    reps[("history", "0")]["item"]["messages"][0]["content"] = "[[GENERATE_BAD"
    with pytest.raises(ValueError, match="original setting"):
        runner.make_jobs(requests, reps, rows, expected=2)


def test_third_judge_uses_only_complete_provenanced_disagreements(tmp_path):
    requests, reps, rows = inputs()
    jobs = runner.make_jobs(requests, reps, rows, expected=2)
    payload = json.dumps(jobs, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    dirs = []
    for family in ("qwen", "gemma"):
        directory = tmp_path / family
        (directory / "rows_private").mkdir(parents=True)
        manifest = {"stage": "partial_dev_repair_candidate_judge", "family": family, "jobs": len(jobs),
                    "jobs_digest_private": hashlib.sha256(payload).hexdigest(), "threshold": -2.0,
                    "full_repair_complete": False, "model_revision": family}
        (directory / "manifest_private.json").write_text(json.dumps(manifest))
        for index, job in enumerate(jobs):
            score = -3.0 if family == "gemma" and index == 1 else 0.0
            (directory / "rows_private" / f"{index:06d}.0000.json").write_text(
                json.dumps({"item_id": job["item_id"], "score": score}))
        dirs.append(directory)
    disputed, revisions = runner.disagreement_jobs(jobs, *dirs, expected=1)
    assert [job["item_id"] for job in disputed] == ["job-1"]
    assert set(revisions) == {"qwen", "gemma"}
    with pytest.raises(ValueError, match="count"):
        runner.disagreement_jobs(jobs, *dirs, expected=2)
    (dirs[0] / "rows_private" / "000000.0000.json").write_text("{")
    with pytest.raises(ValueError, match="coverage"):
        runner.disagreement_jobs(jobs, *dirs, expected=1)


def test_same_value_judge_uses_original_setting_without_mutating_source():
    requests, reps, _ = inputs()
    requests = requests[:1]
    reps[("history", "0")]["item"]["setting"]["new_value"] = "old"
    before = copy.deepcopy(reps)
    rows = {(0, 0): {"failure_reason": None, "text_private": "new"}}
    jobs = runner.make_same_jobs(requests, reps, rows)
    assert len(jobs) == 1 and "original instruction" in str(jobs[0]["messages"])
    assert reps == before
    requests[0]["item_private"]["setting"]["old_value"] = "tampered"
    with pytest.raises(ValueError, match="focus mismatch"):
        runner.make_same_jobs(requests, reps, rows)


def test_retry_judge_replays_prior_checkpoint_provenance(tmp_path, monkeypatch):
    requests, reps, _ = inputs()
    for i in range(3, 5):
        request = copy.deepcopy(requests[0])
        request.update(request_id=f"job-{i}", key_private=["history", str(i)])
        requests.append(request)
        reps[("history", str(i))] = copy.deepcopy(reps[("history", "0")])
    for request in requests:
        request["prior_failures"] = ["old_present"]
    prepared, original = tmp_path / "prepared", tmp_path / "original"
    prepared.write_text("prepared")
    original.write_text('{}\n')
    retry0, retry1 = tmp_path / "retry0", tmp_path / "retry1"
    shard0, shard1 = tmp_path / "shard0", tmp_path / "shard1"
    for directory in (shard0, shard1):
        directory.mkdir()
        (directory / "manifest_private.json").write_text(json.dumps({"model_revision": "synthetic"}))
    for shard, directory in enumerate((retry0, retry1)):
        directory.mkdir()
        manifest = {"stage": "dev_repair_corrected_retry_candidates", "shard": shard,
                    "physical_gpu": str(shard), "prepared_digest_private": hashlib.sha256(b"prepared").hexdigest(),
                    "previous_attempts_digest_private": "synthetic", "requests": len(requests[shard::2]),
                    "template_input": "native_token_ids", "thinking": False, "temperature": 0,
                    "max_new_tokens": 64, "stopped_events_excluded": 7, "prior_failures_preserved": True,
                    "original_checkpoint_writes": 0, "judges_complete": False,
                    "code_commit": "synthetic", "model_revision": "synthetic"}
        (directory / "manifest_private.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(runner, "load_pending", lambda args: (requests, "synthetic"))
    monkeypatch.setattr(runner, "focus_representatives", lambda source: reps)
    monkeypatch.setattr(runner, "load_attempts", lambda directory, subset:
                        {(i, 0): {"failure_reason": None, "text_private": "new"} for i in range(len(subset))})
    args = SimpleNamespace(prepared=prepared, original=original, retry0=retry0, retry1=retry1,
                           shard0=shard0, shard1=shard1, expected=5)
    assert len(runner.load_retry_jobs(args)) == 5
    monkeypatch.setattr(runner, "load_attempts", lambda directory, subset:
                        {(i, 0): {"failure_reason": None, "text_private": "new"}
                         for i in range(2 if directory.parent == retry0 else 0)})
    args.expected = 2
    assert len(runner.load_retry_jobs(args)) == 2
    args.expected = 3
    with pytest.raises(ValueError, match="subset"):
        runner.load_retry_jobs(args)
    prepared.write_text("changed")
    with pytest.raises(ValueError, match="provenance"):
        runner.load_retry_jobs(args)
