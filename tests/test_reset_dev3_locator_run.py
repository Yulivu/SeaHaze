import json
import subprocess
import sys

from scripts import reset_dev3_noninterference_run as noninterference
from scripts.reset_dev3_locator_run import locator_summary, shared_noninterference_identity
from seahaze.reset.private_checkpoints import Checkpoints, digest


def test_locator_plan_without_input_does_not_load_model(tmp_path):
    args = [sys.executable, "-m", "scripts.reset_dev3_locator_run"]
    for name in ("original", "manifest", "release", "model", "run"):
        args += [f"--{name}", str(tmp_path / name)]
    args += ["--family", "qwen", "--revision", "0" * 40, "--gpu", "0"]
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["loads_model"] is False
    assert set(report["missing"]) == {"original", "manifest", "release"}
    assert not (tmp_path / "run").exists()


def test_locator_summary_uses_gold_only_after_predictions_are_frozen():
    items = [{"item_id": "a", "operation": "revise", "r_count": 4,
              "positions": {"setting_message_index": 1, "update_message_index": 3}},
             {"item_id": "b", "operation": "keep", "r_count": 4}]
    predictions = [{"item_id": "a", "operation": "revise", "accepted": True,
                    "best": {"old_index": 1, "update_index": 3}},
                   {"item_id": "b", "operation": "keep", "accepted": True, "best": None}]
    summary = locator_summary(items, predictions)["all"]
    assert summary["accepted_correct"] == 1 and summary["keep_false"] == 1


def test_shared_and_standalone_noninterference_use_same_manifest(tmp_path, monkeypatch):
    paths = {name: tmp_path / name for name in ("original", "manifest", "release", "reference")}
    for name, path in paths.items():
        path.write_text(name)
    monkeypatch.setattr(noninterference, "model_files", lambda path, **kwargs: {"weights": "model"})
    monkeypatch.setattr(noninterference.importlib.metadata, "version", lambda name: "test")
    original = [{"item_id": "a"}]
    copies = [{"item_id": "b"}]
    common = {name: paths[name] for name in ("original", "manifest", "release")}
    provenance = noninterference.identity(original, "qwen", tmp_path, "0" * 40, "0", common)
    provenance.update(stage="dev3_locator", input_sha256=digest(original))
    shared = shared_noninterference_identity(provenance, copies, paths["reference"])
    standalone = noninterference.identity(copies, "qwen", tmp_path, "0" * 40, "0", paths)
    assert shared == standalone
    with Checkpoints(tmp_path / "run", shared, ["one"]) as store:
        store.save("one", {"value": 1})
    with Checkpoints(tmp_path / "run", standalone, ["one"]) as store:
        assert store.load() == {"one": {"value": 1}}
