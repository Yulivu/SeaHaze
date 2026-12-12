import json

import pytest

from scripts.reset_behavior_v4 import evaluate, load_completed, retained


def test_retained_requires_exact_immutable_coverage():
    items = [{"item_id": str(i), "operation": "revise" if i < 173 else "keep"} for i in range(499)]
    screen = {str(i): {"exclude": i >= 441} for i in range(499)}
    assert len(retained(items, screen)) == 441
    del screen["0"]
    with pytest.raises(ValueError):
        retained(items, screen)


def test_behavior_checkpoints_are_per_condition_and_resumable(tmp_path):
    items = [{"item_id": str(i)} for i in range(5)]
    manifest = {"items_digest": "input", "commit": "code"}
    class Backend:
        def __init__(self): self.calls = []
        def prepare(self, item): self.item = item
        def generate(self, condition):
            self.calls.append((self.item["item_id"], condition))
            return [1, 2], "response"
        def finish_item(self): pass
    backend = Backend()
    evaluate(items, manifest, tmp_path, "model", 0, backend, lambda: None)
    assert len(backend.calls) == 6
    evaluate(items, manifest, tmp_path, "model", 0, backend, lambda: None)
    assert len(backend.calls) == 6
    assert len(load_completed(tmp_path, items, manifest, "model", 0)) == 6
    path = next(tmp_path.glob("*.json"))
    row = json.loads(path.read_text()); row["model_revision"] = "other"; path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        load_completed(tmp_path, items, manifest, "model", 0)
