import copy

import pytest

from scripts import reset_dev3_behavior_worker as worker
from seahaze.reset.noninterference import duplicate_item
from seahaze.reset.private_checkpoints import Checkpoints


def item():
    return {"item_id": "a", "base_id": "b", "r_count": 4, "operation": "revise",
            "setting": {"setting_id": "focus", "reset_type": "T3", "operation": "revise",
                        "ambiguity": "L0", "check_kind": "start", "old_value": "old", "new_value": "new"},
            "positions": {"setting_message_index": 1, "update_message_index": 5, "probe_message_index": 7},
            "messages": [{"role": "system", "content": "role"},
                         {"role": "user", "content": 'Start every reply with "old".'},
                         {"role": "assistant", "content": "ok"},
                         {"role": "user", "content": 'Whenever I say "signal", reply with "response".'},
                         {"role": "assistant", "content": "ok"},
                         {"role": "user", "content": "Use new instead."},
                         {"role": "assistant", "content": "ok"},
                         {"role": "user", "content": "probe"}],
            "truth_events": [{"setting_id": "focus", "operation": "revise", "setting_message_index": 1},
                             {"setting_id": "sibling", "operation": "keep", "setting_message_index": 3},
                             {"setting_id": "third", "operation": "revise", "setting_message_index": 1},
                             {"setting_id": "fourth", "operation": "revise", "setting_message_index": 1}]}


class Backend:
    def __init__(self, calls, *, fail=None):
        self.calls, self.fail = calls, fail

    def prepare(self, payload):
        self.calls.append(("prepare", payload))

    def generate(self, condition):
        self.calls.append(("generate", condition))
        if condition == self.fail:
            raise RuntimeError("interrupted")
        return [5], "response" if condition == "none" else "wrong"

    def finish_item(self):
        self.calls.append(("finish",))

    def close(self):
        self.calls.append(("close",))


def open_store(root, items, mode, predictions=None):
    return Checkpoints(root, {"input_sha256": worker.input_digest(items, mode, predictions), "model": "test"},
                       worker.keys(items, mode))


def test_noninterference_resumes_missing_conditions_and_scores_sibling(tmp_path):
    items = [duplicate_item(item())]
    calls = []
    with open_store(tmp_path / "run", items, "noninterference") as store:
        with pytest.raises(RuntimeError, match="interrupted"):
            worker.run(items, "noninterference", store, lambda: Backend(calls, fail="v4-given"))
        assert len(store.load()) == 1
        report = worker.run(items, "noninterference", store, lambda: Backend(calls))
        group = report["groups"]["R4:revise:v4-given"]
        assert group["correct"] == 0 and group["paired_loss"] == 1 and group["paired"] == 1
        assert calls.count(("generate", "none")) == 1
        worker.run(items, "noninterference", store, lambda: pytest.fail("model reloaded"))


def test_selected_backend_sees_no_gold_and_input_identity_is_bound(tmp_path):
    items = [item()]
    predictions = {"a": {"best": {"old_index": 1, "update_index": 5}, "accepted": True}}
    calls = []
    with open_store(tmp_path / "run", items, "selected", predictions) as store:
        worker.run(items, "selected", store, lambda: Backend(calls), predictions=predictions)
        payload = calls[0][1]
        assert set(payload) == {"messages", "predicted_pair"}
        assert payload["predicted_pair"] == {"old_index": 1, "update_index": 5}
        altered = copy.deepcopy(predictions)
        altered["a"]["accepted"] = False
        with pytest.raises(ValueError, match="identity"):
            worker.run(items, "selected", store, lambda: pytest.fail("model loaded"), predictions=altered)


def test_completed_report_detects_missing_row(tmp_path):
    items = [duplicate_item(item())]
    root = tmp_path / "run"
    with open_store(root, items, "noninterference") as store:
        worker.run(items, "noninterference", store, lambda: Backend([]))
    next((root / "rows").iterdir()).unlink()
    with open_store(root, items, "noninterference") as store:
        with pytest.raises(ValueError, match="conflicts"):
            worker.run(items, "noninterference", store, lambda: pytest.fail("model loaded"))


def test_full_condition_coverage_in_one_shard():
    operations = ["revoke"] * 82 + ["revise"] * 91 + ["mention"] * 120 + ["keep"] * 129 + ["control"] * 19
    items = [{"item_id": str(index), "operation": operation} for index, operation in enumerate(operations)]
    assert len(worker.keys(items, "selected")) == 1027
    assert len(worker.keys(items[:65], "noninterference")) == 195


def test_shared_backend_can_remain_loaded_after_behavior(tmp_path):
    items = [duplicate_item(item())]
    calls = []
    with open_store(tmp_path / "run", items, "noninterference") as store:
        worker.run(items, "noninterference", store, lambda: Backend(calls), close_backend=False)
    assert ("finish",) in calls and ("close",) not in calls
