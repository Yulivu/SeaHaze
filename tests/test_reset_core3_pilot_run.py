import datetime as dt
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from scripts.reset_core3_pilot_run import (done_qwen, gemma_pending, init, ready_for_pilot,
                                           smoke, verified_records)
from seahaze.reset.construction import EventPlan
from seahaze.reset.runner import VLLMTextProvider
from seahaze.reset.types import Ambiguity, Operation, ResetType


class FakeProvider(VLLMTextProvider):
    def __init__(self, family):
        self.config = SimpleNamespace(model_path=f"models/{family}", chat_template_kwargs={"enable_thinking": False})
        self.calls = 0

    def generate(self, jobs, *, max_new_tokens, seed):
        self.calls += 1
        text = "no" if "replacement value" in jobs[0]["messages"][0]["content"] else "yes"
        return [SimpleNamespace(text=text, output_tokens=1, provider_status="stop") for _ in jobs]


def setup_plans(tmp_path):
    folders, models = {}, {}
    for split in ("demo", "core3"):
        folder = tmp_path / split
        (folder / "items").mkdir(parents=True)
        event = EventPlan(setting_id=f"{split}-event", reset_type=ResetType.T2, operation=Operation.REVOKE,
                          ambiguity=Ambiguity.L0, setting_position=0.2, update_position=0.7,
                          setting_text="Call me Rowan.", old_value="Rowan", new_value=None,
                          metadata={"l0_update_text": "Stop using that name."})
        row = {"status": "event_plan_only", "assignment": {"pilot_index": 0},
               "events": [asdict(event)], "probe": "Hello?"}
        (folder / "items/000.json").write_text(json.dumps(row))
        (folder / "summary.json").write_text(json.dumps({"stage": "pilot_event_plans_only", "split": split,
                                                         "planned": 1}))
        folders[split] = folder
    for family in ("qwen", "gemma"):
        models[family] = tmp_path / family
        models[family].mkdir()
    return folders, models


def test_item_checkpoints_are_resumable_and_bind_exact_plans(tmp_path):
    folders, models = setup_plans(tmp_path)
    root = tmp_path / "runtime"
    deadline = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)
    result = init(root, folders, models=models, commit="a" * 40, deadline=deadline, expected=1)
    assert result["stage"] == "pilot_runtime_prepared_not_queued"
    records = verified_records(root)
    qwen, gemma = FakeProvider("qwen"), FakeProvider("gemma")
    assert done_qwen(root, records, qwen, deadline, reclaim=tmp_path)
    assert qwen.calls == 4 and gemma_pending(root, records, gemma, deadline, reclaim=tmp_path) == 2
    assert gemma.calls == 4
    assert len(list(tmp_path.glob("publish_request_pilot_*.json"))) == 4
    assert done_qwen(root, records, qwen, deadline, reclaim=tmp_path)
    assert gemma_pending(root, records, gemma, deadline, reclaim=tmp_path) == 0 and qwen.calls == 4 and gemma.calls == 4
    path = folders["demo"] / "items/000.json"
    row = json.loads(path.read_bytes())
    row["probe"] = "A changed probe."
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="plan changed"):
        verified_records(root)


def test_smoke_and_p1_dependency_are_independent_of_real_gpu(tmp_path):
    smoke("qwen", FakeProvider("qwen"))
    smoke("gemma", FakeProvider("gemma"))
    assert not ready_for_pilot(tmp_path)
    for gpu in (0, 1):
        folder = tmp_path / f"selected_worker_gpu{gpu}"
        folder.mkdir()
        (folder / "judge_complete.json").write_text('{"complete":true}')
    (tmp_path / "selected_result").mkdir()
    (tmp_path / "selected_result/RESULT_SELECTED.md").write_text("ok")
    assert not ready_for_pilot(tmp_path)
    (tmp_path / "publish_request_selected_report.result.json").write_text('{"ok":false}')
    assert not ready_for_pilot(tmp_path)
    (tmp_path / "publish_request_selected_report.result.json").write_text('{"ok":true}')
    assert ready_for_pilot(tmp_path)


def test_expired_deadline_does_not_generate_item(tmp_path):
    folders, models = setup_plans(tmp_path)
    root = tmp_path / "runtime"
    init(root, folders, models=models, commit="a" * 40,
         deadline=dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1), expected=1)
    provider = FakeProvider("qwen")
    deadline = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=1)
    assert done_qwen(root, verified_records(root), provider, deadline) is False
    assert provider.calls == 0 and not (root / "qwen_complete.json").exists()
