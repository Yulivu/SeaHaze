import json

import pytest

from scripts.reset_mistral_p4 import CONDITIONS, build, checkpoints, evaluate, hook_unsupported


def test_build_filters_exact_retained_changes(tmp_path, monkeypatch):
    from seahaze.reset import input_guard

    monkeypatch.setattr(input_guard, "require_resolved_histories", lambda items: None)
    behavior = tmp_path / "behavior"
    behavior.mkdir()
    items = [{"item_id": str(i), "operation": "revoke" if i < 173 else "keep"} for i in range(441)]
    raw = json.dumps({"items": items}).encode()
    (behavior / "items_private.json").write_bytes(raw)
    import hashlib
    (behavior / "manifest_private.json").write_text(json.dumps({"items_digest": hashlib.sha256(raw).hexdigest()}))
    out = tmp_path / "mistral"
    manifest = build(behavior, out, "a" * 40)
    assert manifest["items"] == 173
    assert manifest["conditions"] == list(CONDITIONS)
    assert len(json.loads((out / "items_private.json").read_bytes())["items"]) == 173


def test_checkpoints_resume_without_rerunning_and_publish_only_complete_items(tmp_path):
    items = [{"item_id": str(i)} for i in range(3)]
    manifest = {"items_digest": "digest", "commit": "a" * 40}
    directory = tmp_path / "rows"
    directory.mkdir()

    class Backend:
        calls = []
        fail = True

        def prepare(self, item):
            self.item = item

        def generate(self, condition):
            self.calls.append((self.item["item_id"], condition))
            if self.fail and self.item["item_id"] == "0" and condition == CONDITIONS[2]:
                raise RuntimeError("interrupted")
            return [1], "answer"

        def finish_item(self):
            pass

    backend = Backend()
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluate(items, manifest, directory, "revision", 0, backend, lambda: None, tmp_path)
    assert len(list(directory.glob("*.json"))) == 2
    assert not list(tmp_path.glob("publish_request_*.json"))
    backend.fail = False
    evaluate(items, manifest, directory, "revision", 0, backend, lambda: None, tmp_path)
    assert len(list(directory.glob("*.json"))) == 8
    assert len(list(tmp_path.glob("publish_request_*.json"))) == 2
    assert backend.calls.count(("0", CONDITIONS[0])) == 1
    assert backend.calls.count(("0", CONDITIONS[1])) == 1
    evaluate(items, manifest, directory, "revision", 0, backend, lambda: None, tmp_path)
    assert len(backend.calls) == 9


def test_only_explicit_v4_hook_incompatibility_is_skipped(tmp_path):
    assert hook_unsupported(ValueError("attention hook is not supported"))
    assert not hook_unsupported(RuntimeError("CUDA out of memory"))
    assert not hook_unsupported(ValueError("invalid position"))
    items, manifest = [{"item_id": "0"}], {"items_digest": "digest", "commit": "a" * 40}
    directory = tmp_path / "rows"
    directory.mkdir()

    class Backend:
        def prepare(self, item):
            pass

        def generate(self, condition):
            if condition == "v4-given":
                raise ValueError("attention hook is not supported")
            return [1], "answer"

        def finish_item(self):
            pass

    evaluate(items, manifest, directory, "revision", 0, Backend(), lambda: None, tmp_path)
    rows = checkpoints(directory, items, manifest, "revision", 0)
    assert rows[0, "v4-given"]["skipped"] is True
    assert all(not rows[0, c].get("skipped") for c in CONDITIONS if c != "v4-given")
