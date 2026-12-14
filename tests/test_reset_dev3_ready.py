import json
import subprocess
import sys

import pytest

from scripts import reset_dev3_ready


def config(tmp_path):
    return {"gpu": "0", "original": str(tmp_path / "original"), "manifest": str(tmp_path / "manifest"),
            "events": str(tmp_path / "events"), "reference": str(tmp_path / "reference"),
            "thresholds": str(tmp_path / "thresholds"),
            "models": {family: {"path": str(tmp_path / family), "revision": digit * 40}
                       for family, digit in (("qwen", "0"), ("gemma", "1"), ("mistral", "2"))}}


@pytest.mark.parametrize("stage", ["selfcheck", "reissue44", "locate", "noninterference", "all"])
def test_plan_has_no_model_or_filesystem_side_effects(tmp_path, stage):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config(tmp_path)))
    result = subprocess.run([sys.executable, "-m", "scripts.reset_dev3_ready", stage,
                             "--config", str(path), "--run", str(tmp_path / "run"), "--resume"],
                            capture_output=True, text=True, check=True)
    assert isinstance(json.loads(result.stdout), dict)
    assert not (tmp_path / "run").exists()


def test_all_shares_behavior_backend_with_noninterference(tmp_path, monkeypatch):
    calls = []

    def fake_invoke(args, *, execute, gpu):
        calls.append(args)
        return {"stage": "plan"}

    monkeypatch.setattr(reset_dev3_ready, "invoke", fake_invoke)
    reset_dev3_ready.run("all", config(tmp_path), tmp_path / "run", execute=False)
    locator = [args for args in calls if args[2] == "scripts.reset_dev3_locator_run"]
    assert len(locator) == 2
    assert all("--reference" in args and "--noninterference-run" in args for args in locator)


def test_selfcheck_plan_does_not_require_data_or_behavior_model(tmp_path):
    full = config(tmp_path)
    minimal = {"gpu": full["gpu"], "models": {name: full["models"][name] for name in ("gemma", "qwen")}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(minimal))
    result = subprocess.run([sys.executable, "-m", "scripts.reset_dev3_ready", "selfcheck",
                             "--config", str(path), "--run", str(tmp_path / "run")],
                            capture_output=True, text=True, check=True)
    assert set(json.loads(result.stdout)) == {"gemma", "qwen"}
    assert not (tmp_path / "run").exists()


def test_all_schedules_combined_qwen_first(tmp_path, monkeypatch):
    calls = []

    def fake_invoke(args, *, execute, gpu):
        calls.append(args)
        return {"statuses": {"accepted": 44}}

    monkeypatch.setattr(reset_dev3_ready, "invoke", fake_invoke)
    monkeypatch.setattr(reset_dev3_ready, "joint_selfcheck", lambda root, fixture: {"counts": {"both_correct": 46}})
    reset_dev3_ready.run("all", config(tmp_path), tmp_path / "run", execute=True)
    assert sum(args[2] == "scripts.reset_dev3_qwen_first" for args in calls) == 1
    first_round = [args for args in calls if args[2] == "scripts.reset_dev3_reissue_run"
                   and "--attempt" in args and args[args.index("--attempt") + 1] == "0"]
    assert len(first_round) == 1 and first_round[0][first_round[0].index("--family") + 1] == "gemma"


def test_existing_execution_requires_explicit_resume(tmp_path):
    path, run = tmp_path / "config.json", tmp_path / "run"
    path.write_text(json.dumps(config(tmp_path)))
    run.mkdir()
    result = subprocess.run([sys.executable, "-m", "scripts.reset_dev3_ready", "selfcheck",
                             "--config", str(path), "--run", str(run), "--execute"],
                            capture_output=True, text=True)
    assert result.returncode and "inspect its checkpoints" in result.stderr


def test_incomplete_reissue_round_never_publishes(tmp_path, monkeypatch):
    calls = []

    def fake_invoke(args, *, execute, gpu):
        calls.append(args)
        return {"statuses": {"pending_votes": 1}}

    monkeypatch.setattr(reset_dev3_ready, "invoke", fake_invoke)
    with pytest.raises(RuntimeError, match="round incomplete"):
        reset_dev3_ready.run("reissue44", config(tmp_path), tmp_path / "run", execute=True)
    assert all("publish" not in args for args in calls)


def test_one_family_selfcheck_needs_no_other_model(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(reset_dev3_ready, "invoke", lambda args, **kwargs: calls.append(args) or {"ok": True})
    cfg = config(tmp_path)
    cfg["models"] = {"qwen": cfg["models"]["qwen"]}
    assert reset_dev3_ready.run("selfcheck", cfg, tmp_path / "run", execute=True, family="qwen") == {
        "qwen": {"ok": True}}
    assert len(calls) == 1 and calls[0][calls[0].index("--family") + 1] == "qwen"


def test_one_family_locator_can_share_model_and_cache(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(reset_dev3_ready, "invoke", lambda args, **kwargs: calls.append(args) or {})
    cfg = config(tmp_path)
    cfg["immutable_model_cache"] = str(tmp_path / "cache")
    reset_dev3_ready.run("locate", cfg, tmp_path / "run", execute=False, family="mistral",
                         with_noninterference=True)
    assert len(calls) == 1
    assert calls[0][calls[0].index("--family") + 1] == "mistral"
    assert "--reference" in calls[0] and "--immutable-model-cache" in calls[0]
    with pytest.raises(ValueError, match="family"):
        reset_dev3_ready.run("reissue44", cfg, tmp_path / "run", execute=False, family="qwen")


def test_all_routes_cache_into_nested_commands(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(reset_dev3_ready, "invoke", lambda args, **kwargs: calls.append(args) or {
        "statuses": {"accepted": 44}})
    monkeypatch.setattr(reset_dev3_ready, "joint_selfcheck", lambda root, fixture: {})
    cfg = config(tmp_path)
    cfg["selfcheck_fixture"] = str(tmp_path / "replay.json")
    cfg["immutable_model_cache"] = str(tmp_path / "cache")
    reset_dev3_ready.run("all", cfg, tmp_path / "run", execute=True)
    combined = next(args for args in calls if args[2] == "scripts.reset_dev3_qwen_first")
    assert "--immutable-model-cache" not in combined
    assert "--immutable-model-cache" in json.loads(combined[combined.index("--selfcheck-args") + 1])
    assert "--immutable-model-cache" in json.loads(combined[combined.index("--reissue-args") + 1])
    assert all("--immutable-model-cache" in args for args in calls if args is not combined)
    for flag in ("--selfcheck-args", "--reissue-args"):
        nested = json.loads(combined[combined.index(flag) + 1])
        assert nested[nested.index("--selfcheck-fixture") + 1] == cfg["selfcheck_fixture"]
