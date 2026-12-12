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


def test_explicit_alternative_conditions_resume(tmp_path):
    items = [{"item_id": "item"}]
    manifest = {"items_digest": "input", "commit": "code"}
    class Backend:
        def prepare(self, item): pass
        def generate(self, condition): return [1], condition
        def finish_item(self): pass
    conditions = ("v4-selected", "CICM-selected")
    evaluate(items, manifest, tmp_path, "model", 0, Backend(), lambda: None, conditions=conditions)
    assert len(load_completed(tmp_path, items, manifest, "model", 0, conditions=conditions)) == 2
    with pytest.raises(ValueError):
        load_completed(tmp_path, items, manifest, "model", 0)


def test_resume_checks_intervention_metadata(tmp_path):
    items = [{"item_id": "x"}]
    manifest = {"items_digest": "input", "commit": "code"}
    class Backend:
        span = [1, 3]
        def prepare(self, item): pass
        def checkpoint_metadata(self): return {"span": self.span}
        def generate(self, condition):
            if condition == "b": raise RuntimeError("interrupted")
            return [1], "a"
        def finish_item(self): pass
    backend = Backend()
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluate(items, manifest, tmp_path, "model", 0, backend, lambda: None, conditions=("a", "b"))
    backend.span = [2, 3]
    with pytest.raises(ValueError, match="metadata differs"):
        evaluate(items, manifest, tmp_path, "model", 0, backend, lambda: None, conditions=("a", "b"))
