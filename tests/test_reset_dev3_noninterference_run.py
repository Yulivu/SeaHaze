import json
import subprocess
import sys

from scripts import reset_dev3_noninterference_run as runner


def test_plan_reports_missing_without_loading_model(tmp_path):
    run = tmp_path / "run"
    args = [sys.executable, "-m", "scripts.reset_dev3_noninterference_run"]
    for name in ("original", "manifest", "release", "reference", "model"):
        args += [f"--{name}", str(tmp_path / name)]
    args += ["--run", str(run), "--family", "qwen", "--revision", "0" * 40, "--gpu", "0"]
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    plan = json.loads(result.stdout)
    assert plan["loads_model"] is False and len(plan["missing"]) == 4
    assert not run.exists()


def test_input_loader_passes_validated_release_to_preparation(tmp_path, monkeypatch):
    paths = [tmp_path / name for name in ("original", "manifest", "release", "reference")]
    paths[0].write_text("original")
    paths[1].write_text("{}")
    ids = {str(i) for i in range(44)}
    release = {"version": "dev3-reissued-v1", "items": ["new"],
               "mapping": [{"item_id": value, "verdict": {"accepted": True}} for value in ids]}
    paths[2].write_text(json.dumps(release))
    paths[3].write_text("{}")
    monkeypatch.setattr(runner, "historical_partition", lambda data, manifest: (["old"], ids))
    seen = []
    monkeypatch.setattr(runner, "validate_reissued", lambda old, new, failed: seen.append((old, new, failed)))
    monkeypatch.setattr(runner, "validate_noninterference", lambda old, new, reference, failed: {"items": ["probe"]})
    assert runner.load_inputs(*paths) == ["probe"]
    assert seen == [(["old"], ["new"], ids)]
