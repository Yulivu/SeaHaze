import datetime as dt
import json
from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from scripts.reset_core3_pilot_event_run import event_state, gemma_pass, qwen_pass
from scripts.reset_core3_pilot_finish import retry_counts
from seahaze.reset.construction import EventPlan
from seahaze.reset.runner import VLLMTextProvider
from seahaze.reset.types import Ambiguity, Operation, ResetType


class FakeProvider(VLLMTextProvider):
    def __init__(self, family, *, reject_first=None):
        self.config = SimpleNamespace(model_path=f"models/{family}", chat_template_kwargs={"enable_thinking": False})
        self.family = family
        self.reject_first = reject_first
        self.calls = Counter()

    def generate(self, jobs, *, max_new_tokens, seed, **kwargs):
        responses = []
        for job in jobs:
            event_id = job["item_id"]
            replacement = "replacement value" in job["messages"][0]["content"]
            kind = "replacement" if replacement else "ordinary"
            self.calls[event_id, kind] += 1
            text = "no" if replacement or (event_id == self.reject_first and kind == "ordinary"
                                           and self.calls[event_id, kind] == 1) else "yes"
            responses.append(SimpleNamespace(text=text, output_tokens=1, provider_status="stop"))
        return responses


def setup_run(tmp_path):
    for folder in ("qwen", "gemma", "event_requests", "event_responses"):
        (tmp_path / folder).mkdir()
    events = [EventPlan(setting_id=key, reset_type=ResetType.T2, operation=Operation.REVOKE,
                        ambiguity=Ambiguity.L0, setting_position=0.2, update_position=0.7,
                        setting_text="Call me Jordan.", old_value="Jordan", new_value=None,
                        metadata={"l0_update_text": "Stop using that name."}) for key in ("failed-first", "sibling")]
    record = {"status": "event_plan_only", "assignment": {"pilot_index": 0},
              "events": [asdict(event) for event in events], "probe": "Hello?"}
    return {"demo-000": record}, {family: f"models/{family}" for family in ("qwen", "gemma")}


def test_failed_event_only_retries_and_resumes_with_bound_votes(tmp_path):
    records, models = setup_run(tmp_path)
    deadline = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)
    qwen, gemma = FakeProvider("qwen"), FakeProvider("gemma", reject_first="failed-first")
    assert not qwen_pass(tmp_path, records, qwen, deadline, models, reclaim=tmp_path)
    assert gemma_pass(tmp_path, records, gemma, deadline, reclaim=tmp_path) == 2
    assert not qwen_pass(tmp_path, records, qwen, deadline, models, reclaim=tmp_path)
    assert gemma_pass(tmp_path, records, gemma, deadline, reclaim=tmp_path) == 1
    assert qwen_pass(tmp_path, records, qwen, deadline, models, reclaim=tmp_path)
    assert qwen.calls["sibling", "ordinary"] == gemma.calls["sibling", "ordinary"] == 1
    assert qwen.calls["failed-first", "ordinary"] == gemma.calls["failed-first", "ordinary"] == 2
    assert len(list((tmp_path / "event_requests").glob("*.json"))) == 3
    assert len(list((tmp_path / "event_responses").glob("*.json"))) == 3
    assert retry_counts(tmp_path, records)["demo"] == {"T2:revoke": 1}
    q = json.loads((tmp_path / "qwen/demo-000.json").read_bytes())
    g = json.loads((tmp_path / "gemma/demo-000.json").read_bytes())
    assert set(q["results"]) == {"failed-first", "sibling"}
    assert q["qwen_change"]["votes_private"] == g["gemma_change"]["votes_private"] == {
        "failed-first": True, "sibling": True}
    calls = qwen.calls.copy(), gemma.calls.copy()
    assert qwen_pass(tmp_path, records, qwen, deadline, models, reclaim=tmp_path)
    assert gemma_pass(tmp_path, records, gemma, deadline, reclaim=tmp_path) == 0
    assert (qwen.calls, gemma.calls) == calls


def test_deadline_and_corrupt_checkpoint_fail_closed(tmp_path):
    records, models = setup_run(tmp_path)
    past = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=1)
    qwen = FakeProvider("qwen")
    assert not qwen_pass(tmp_path, records, qwen, past, models)
    assert not qwen.calls
    future = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)
    assert not qwen_pass(tmp_path, records, qwen, future, models)
    path = tmp_path / "event_requests/demo-000.00.01.json"
    row = json.loads(path.read_bytes())
    row["parent_sha256"] = "bad"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="identity"):
        event_state(tmp_path, records["demo-000"], "demo-000", 0, models)


def test_event_retry_exhaustion_does_not_regenerate_sibling(tmp_path):
    records, models = setup_run(tmp_path)
    deadline = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)
    qwen, gemma = FakeProvider("qwen"), FakeProvider("gemma")
    def reject_all(jobs, *, max_new_tokens, seed, **kwargs):
        results = FakeProvider.generate(gemma, jobs, max_new_tokens=max_new_tokens, seed=seed, **kwargs)
        if jobs[0]["item_id"] == "failed-first" and "replacement value" not in jobs[0]["messages"][0]["content"]:
            results[0].text = "no"
        return results
    gemma.generate = reject_all
    for _ in range(11):
        if qwen_pass(tmp_path, records, qwen, deadline, models):
            break
        gemma_pass(tmp_path, records, gemma, deadline)
    assert json.loads((tmp_path / "qwen/demo-000.json").read_bytes())["status"] == "event_retry_exhausted"
    assert qwen.calls["failed-first", "ordinary"] == 10
    assert qwen.calls["sibling", "ordinary"] == 1
    assert not (tmp_path / "gemma/demo-000.json").exists()
