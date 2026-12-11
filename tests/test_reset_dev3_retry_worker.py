import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import reset_dev3_retry_worker as worker
from seahaze.reset.api import APIResult
from seahaze.reset.construction import EventPlan
from seahaze.reset.fresh_event_retry import new_state
from seahaze.reset.runner import VLLMTextProvider
from seahaze.reset.types import Ambiguity, Operation, ResetType


class FakeQwen(VLLMTextProvider):
    def __init__(self):
        self.config = SimpleNamespace(model_path="qwen-model", chat_template_kwargs={"enable_thinking": False})
        self.temperatures = []

    def generate(self, jobs, *, max_new_tokens, seed, temperature=0):
        self.temperatures.append(temperature)
        text = "Change the name to guest." if temperature else "yes"
        return [APIResult(text=text, input_tokens=5, output_tokens=3, provider_status="stop") for _ in jobs]


def test_advance_journals_independent_attempt_and_waits_for_matching_gemma(tmp_path):
    for name in ("requests", "votes", "items"):
        (tmp_path / name).mkdir()
    event = EventPlan(setting_id="s0", reset_type=ResetType.T2, operation=Operation.REVISE,
                      ambiguity=Ambiguity.L1, setting_position=0.2, update_position=0.7,
                      setting_text='Call me "friend".', old_value="friend", new_value="guest")
    candidate = {"events": [asdict(event)], "assignment": {}, "probe": "hello"}
    state = new_state(source_id="source", events=candidate["events"])
    snapshot = {"state": state, "status": "active", "tried_sources": ["source"]}
    qwen = FakeQwen()
    kwargs = {"qwen": qwen, "root": tmp_path, "sources": {"source": []}, "tokenizers": {},
              "gemma_model": Path("gemma-model")}
    snapshot = worker.advance(snapshot, candidate, 0, **kwargs)
    assert snapshot["state"]["events"]["s0"]["attempts"] == 1
    snapshot = worker.advance(snapshot, candidate, 0, **kwargs)
    assert snapshot["state"]["events"]["s0"]["qwen"] is True
    assert worker.advance(snapshot, candidate, 0, **kwargs) == snapshot
    request = next((tmp_path / "requests").glob("*.json"))
    worker.atomic_create(tmp_path / "votes" / request.name, {"key": request.name, "family": "gemma",
                         "event_id": "s0", "vote": True, "model_path_private": "gemma-model"})
    snapshot = worker.advance(snapshot, candidate, 0, **kwargs)
    assert snapshot["state"]["events"]["s0"]["gemma"] is True
    assert qwen.temperatures == [0.7, 0]


def test_atomic_create_never_overwrites_an_existing_artifact(tmp_path):
    path = tmp_path / "artifact.json"
    worker.atomic_create(path, {"version": 1})
    worker.atomic_create(path, {"version": 1})
    with pytest.raises(ValueError, match="differs"):
        worker.atomic_create(path, {"version": 2})
    assert path.read_text() == '{"version":1}\n'


def test_checked_item_uses_serialized_event_values(monkeypatch):
    event = EventPlan(setting_id="s0", reset_type=ResetType.T2, operation=Operation.KEEP,
                      ambiguity=Ambiguity.L0, setting_position=0.2, update_position=0.7,
                      setting_text='Call me "friend".', old_value="friend", new_value="guest", probe="Next?")
    raw = json.loads(json.dumps(asdict(event)))
    candidate = {"events": [raw], "assignment": {"pilot_index": 1, "event_seed": 1,
                 "source_id": "source", "r_count": 1}, "probe": "Next?"}
    assembled = {"messages": [{"role": "user", "content": "Hi"}],
                 "event_positions": [{"setting_message_index": 0, "update_message_index": None}],
                 "truth_events": [], "probe_message_index": 0}
    monkeypatch.setattr(worker, "assemble_fresh_history", lambda **kw: assembled)
    monkeypatch.setattr(worker, "render_checked_fresh_prompt", lambda **kw: None)
    monkeypatch.setattr(worker, "exact_template", lambda *args: True)
    monkeypatch.setattr(worker, "add_latest_instruction", lambda messages: messages)
    monkeypatch.setattr(worker, "replies_valid", lambda row: True)
    monkeypatch.setattr(worker, "preflight", lambda *args: None)
    item = worker.checked_item(candidate, {"events": {}, "source_id": "source"}, [], {"qwen": object()})
    assert item["reset_type"] == "T2" and type(item["reset_type"]) is str
