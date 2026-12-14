import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.reset_list_judge_selfcheck import (
    FIXTURE,
    file_hash,
    fixture_jobs,
    joint_from_checkpoints,
    run_model,
    summarize,
    summarize_joint,
)
from seahaze.reset.api import APIResult
from seahaze.reset.private_checkpoints import Checkpoints, digest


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


def test_fixture_is_blind_and_complete():
    rows = fixture_jobs()
    assert len(rows) == 46
    assert sum(row["expected"] != 0 for row in rows) == 20
    assert len({row["prompt"] for row in rows}) == 46
    assert summarize(rows, {})["groups"]["all"]["missing"] == 46


@pytest.mark.parametrize("version", ["v2", "v3"])
def test_diagnostic_keeps_same_cases_but_cannot_unlock_reissue(tmp_path, version, monkeypatch):
    from scripts.reset_dev3_reissue_run import checked_selfchecks

    original, diagnostic = fixture_jobs(), fixture_jobs(**{f"diagnostic_{version}": True})
    for previous, current in zip(original, diagnostic, strict=True):
        assert previous["prompt"] != current["prompt"]
        assert {**current, "prompt": previous["prompt"]} == previous
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text('{"nonzero":18,"zero":24}')
    root = tmp_path / "qwen"
    identity = {"stage": f"list_judge_diagnostic_{version}", "family": "qwen", "jobs_sha256": digest(diagnostic)}
    with Checkpoints(root, identity, [row["id"] for row in diagnostic]):
        pass
    with pytest.raises(ValueError, match="pre-update rules"):
        checked_selfchecks({"qwen": root}, {}, thresholds, fixture=FIXTURE)
    monkeypatch.setattr("scripts.reset_dev3_reissue_run.REPLAY_SHA256", file_hash(FIXTURE))
    with pytest.raises(ValueError, match="selfcheck model"):
        checked_selfchecks({"qwen": root}, {}, thresholds, fixture=FIXTURE)


def test_interrupted_batch_resume_and_identity(tmp_path):
    rows = fixture_jobs()
    seen = []

    class Provider:
        def __init__(self, fail):
            self.fail = fail
            self.calls = 0

        def generate(self, jobs, **kwargs):
            self.calls += 1
            if self.fail and self.calls == 2:
                raise RuntimeError("interrupted")
            assert all(set(job) == {"messages"} for job in jobs)
            assert kwargs == {"max_new_tokens": 8, "seed": 7, "temperature": 0}
            seen.extend(jobs)
            return [APIResult("0", 100, 1, "stop") for _ in jobs]

    keys = [row["id"] for row in rows]
    with Checkpoints(tmp_path / "run", {"version": 1}, keys) as store:
        with pytest.raises(RuntimeError, match="interrupted"):
            run_model(rows, store, lambda: Provider(True), batch_size=10, seed=7)
        assert len(store.load()) == 10
    with Checkpoints(tmp_path / "run", {"version": 1}, keys) as store:
        report = run_model(rows, store, lambda: Provider(False), batch_size=10, seed=7)
        assert len(store.load()) == 46
        assert report["groups"]["all"]["completed"] == 46
        assert report["groups"]["zero"]["correct"] == 26
        assert report["gate"] == "not_evaluated_no_approved_threshold"
        assert store.report() == report
        run_model(rows, store, lambda: pytest.fail("model reloaded"), batch_size=10, seed=7)
    assert len(seen) == 46
    with pytest.raises(ValueError, match="identity"):
        with Checkpoints(tmp_path / "run", {"version": 2}, keys):
            pass


def test_completed_report_prevents_silent_reexecution_after_row_loss(tmp_path):
    rows = fixture_jobs()
    keys = [row["id"] for row in rows]

    class Provider:
        def generate(self, jobs, **kwargs):
            return [APIResult("0", 1, 1, "stop") for _ in jobs]

    root = tmp_path / "run"
    with Checkpoints(root, {"v": 1}, keys) as store:
        run_model(rows, store, Provider, batch_size=46, seed=7)
    next((root / "rows").iterdir()).unlink()
    with Checkpoints(root, {"v": 1}, keys) as store:
        with pytest.raises(ValueError, match="conflicts"):
            run_model(rows, store, lambda: pytest.fail("model reloaded"), batch_size=46, seed=7)


def test_corrupt_or_extra_checkpoint_fails_before_loading(tmp_path):
    rows = fixture_jobs()
    keys = [row["id"] for row in rows]
    root = tmp_path / "run"
    with Checkpoints(root, {"v": 1}, keys) as store:
        store.save(keys[0], {"value": 1})
    file = next((root / "rows").iterdir())
    envelope = json.loads(file.read_bytes())
    envelope["result"]["value"] = 2
    file.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="corrupt"):
        with Checkpoints(root, {"v": 1}, keys):
            pass


def test_lock_and_unexpected_row_are_rejected(tmp_path):
    root = tmp_path / "run"
    with Checkpoints(root, {"v": 1}, ["id"]):
        with pytest.raises(BlockingIOError):
            with Checkpoints(root, {"v": 1}, ["id"]):
                pass
    extra = root / "rows" / "unknown.json"
    extra.write_text("{}")
    extra.chmod(0o600)
    with pytest.raises(ValueError, match="unexpected"):
        with Checkpoints(root, {"v": 1}, ["id"]):
            pass


def test_cli_plan_and_unauthorized_execute_have_no_run_side_effect(tmp_path):
    root = tmp_path / "no-output"
    env = os.environ.copy()
    env.pop("RESET_ALLOW_LOCAL_MODEL", None)
    cmd = [sys.executable, "-m", "scripts.reset_list_judge_selfcheck", "--family", "gemma",
           "--model", str(tmp_path / "missing"), "--revision", "0" * 40, "--gpu", "0", "--run", str(root)]
    plan = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    assert json.loads(plan.stdout)["loads_model"] is False
    denied = subprocess.run([*cmd, "--execute"], env=env, capture_output=True, text=True, check=False)
    assert denied.returncode != 0 and "authorized isolated GPU session" in denied.stderr
    assert not root.exists()


def test_truncated_and_bad_format_never_count_as_correct():
    rows = fixture_jobs()[:3]
    def result(text, status):
        from seahaze.reset.update_prompts import parse_list_vote
        return {"text_private": text, "parsed": parse_list_vote(text), "provider_status": status,
                "input_tokens": 1, "output_tokens": 1, "batch_seconds": 0.0}
    completed = {rows[0]["id"]: result("0", "length"), rows[1]["id"]: result("0.", "stop")}
    counts = summarize(rows, completed)["groups"]["all"]
    assert counts["truncated"] == counts["invalid_format"] == counts["missing"] == 1
    assert counts.get("correct", 0) == 0


def test_joint_counts_only_complete_valid_pairs():
    rows = fixture_jobs()[:3]
    def vote(row, status="stop"):
        value = row["expected"]
        return {"text_private": str(value), "parsed": value, "provider_status": status,
                "input_tokens": 1, "output_tokens": 1, "batch_seconds": 0.0}
    qwen = {row["id"]: vote(row) for row in rows}
    gemma = {rows[0]["id"]: vote(rows[0]), rows[1]["id"]: vote(rows[1], "length")}
    report = summarize_joint(rows, qwen, gemma)
    assert report["counts"] == {"total": 3, "paired": 2, "both_correct": 1, "missing_pair": 1}
    assert report["gate"] == "not_evaluated_no_approved_threshold"


def test_joint_report_rebuilds_from_both_completed_stores(tmp_path):
    rows = fixture_jobs()
    answers = {row["prompt"]: str(row["expected"]) for row in rows}

    class Provider:
        def generate(self, jobs, **kwargs):
            return [APIResult(answers[job["messages"][0]["content"]], 1, 1, "stop") for job in jobs]

    paths = {family: tmp_path / family for family in ("qwen", "gemma")}
    for family, path in paths.items():
        identity = {"stage": "list_judge_selfcheck", "family": family,
                    "fixture_sha256": file_hash(FIXTURE), "jobs_sha256": digest(rows)}
        with Checkpoints(path, identity, [row["id"] for row in rows]) as store:
            run_model(rows, store, Provider, batch_size=46, seed=7)
    assert joint_from_checkpoints(paths)["counts"]["both_correct"] == 46
    next((paths["gemma"] / "rows").iterdir()).unlink()
    with pytest.raises(ValueError, match="incomplete"):
        joint_from_checkpoints(paths)
