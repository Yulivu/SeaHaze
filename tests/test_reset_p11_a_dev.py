import json
from types import SimpleNamespace

import pytest

from scripts import reset_p11_a_dev as p11
from seahaze.reset.api import LATEST_PREFIX, APIResult


def items():
    return [
        {"item_id": f"item-{i}", "base_id": f"base-{i}", "messages": [
            {"role": "system", "content": "synthetic role card"},
            {"role": "user", "content": "synthetic question"},
        ]}
        for i in range(3)
    ]


def args(tmp_path):
    source = tmp_path / "items.jsonl"
    source.write_text("".join(json.dumps(item) + "\n" for item in items()))
    return SimpleNamespace(
        execute=True, physical_gpu="0", max_new_tokens=64, gpu_memory_utilization=0.8,
        batch_items=2, max_num_seqs=8, max_model_len=32768, expected_items=3,
        items=source, model=tmp_path / "model", model_repo="synthetic/model",
        model_revision="revision", code_commit="commit", run_id="test",
        out=tmp_path / "output",
    )


def test_resume_preserves_pairs_and_same_backend_conditions(tmp_path, monkeypatch):
    cfg = args(tmp_path)
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(p11, "ensure_gpu_headroom", lambda _gpu: None)
    monkeypatch.setattr(p11, "ensure_preload_capacity", lambda _gpu, _util: None)
    batches = []

    class FakeProvider:
        fail = True

        def __init__(self, runtime):
            assert runtime.chat_template_kwargs == {"enable_thinking": False}

        def generate(self, jobs, *, max_new_tokens):
            assert max_new_tokens == 64
            if len(jobs) == 1 and jobs[0]["item_id"] == "synthetic-smoke":
                return [APIResult("hello", 10, 1)]
            batches.append([job["item_id"] for job in jobs])
            for none, latest in zip(jobs[::2], jobs[1::2], strict=True):
                assert none["condition"] == "none" and latest["condition"] == "latest"
                assert none["item_id"] == latest["item_id"]
                assert none["messages"][0]["content"] == "synthetic role card"
                assert latest["messages"][0]["content"].startswith(LATEST_PREFIX)
            if len(batches) == 2 and FakeProvider.fail:
                raise RuntimeError("synthetic interruption")
            return [APIResult("synthetic answer", 10, 2) for _ in jobs]

    monkeypatch.setattr(p11, "VLLMTextProvider", FakeProvider)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        p11.run(cfg)
    rows_dir = cfg.out / "pairs_private"
    assert len(p11.completed_pairs(rows_dir, items())) == 2
    before = {path: path.read_bytes() for path in rows_dir.glob("*.json")}
    FakeProvider.fail = False
    assert p11.run(cfg) == 0
    assert batches[-1] == ["item-2", "item-2"]
    assert len(p11.completed_pairs(rows_dir, items())) == 3
    assert all(path.read_bytes() == value for path, value in before.items())
    assert all(
        "messages" not in row
        for pair in p11.completed_pairs(rows_dir, items()).values()
        for row in pair["rows"]
    )
    assert p11.run(cfg) == 0


def test_interrupted_private_file_is_preserved(tmp_path):
    rows_dir = tmp_path / "pairs_private"
    rows_dir.mkdir()
    broken = rows_dir / "000000.0000.json"
    broken.write_text('{"item_id":')
    assert p11.completed_pairs(rows_dir, items()) == {}
    pair = {"item_id": "item-0", "rows": [
        {"item_id": "item-0", "condition": condition} for condition in p11.CONDITIONS
    ]}
    p11.save_pair(rows_dir, 0, pair)
    assert broken.read_text() == '{"item_id":'
    assert p11.completed_pairs(rows_dir, items()) == {0: pair}


def test_duplicate_pairs_and_malformed_inputs_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate item IDs"):
        p11.validate_items([items()[0], items()[0]])
    with pytest.raises(ValueError, match="role-card"):
        p11.validate_items([{"item_id": "bad", "messages": [{"role": "user"}]}])
    rows_dir = tmp_path / "pairs_private"
    rows_dir.mkdir()
    pair = {"item_id": "item-0", "rows": [
        {"item_id": "item-0", "condition": condition} for condition in p11.CONDITIONS
    ]}
    p11.save_pair(rows_dir, 0, pair)
    p11.save_pair(rows_dir, 0, pair)
    with pytest.raises(ValueError, match="duplicate completed pair"):
        p11.completed_pairs(rows_dir, items())


def test_gpu_headroom_is_enforced(monkeypatch):
    monkeypatch.setattr(p11.subprocess, "check_output", lambda *a, **k: "1000, 149\n")
    with pytest.raises(RuntimeError, match="headroom"):
        p11.ensure_gpu_headroom("0")
    monkeypatch.setattr(p11.subprocess, "check_output", lambda *a, **k: "1000, 150\n")
    p11.ensure_gpu_headroom("0")


def test_preload_counts_other_processes_against_physical_headroom(monkeypatch):
    monkeypatch.setattr(p11.subprocess, "check_output", lambda *a, **k: "1000, 449\n")
    with pytest.raises(RuntimeError, match="allocation"):
        p11.ensure_preload_capacity("1", 0.30)
    monkeypatch.setattr(p11.subprocess, "check_output", lambda *a, **k: "1000, 450\n")
    p11.ensure_preload_capacity("1", 0.30)
    with pytest.raises(RuntimeError, match="allocation"):
        p11.ensure_preload_capacity("1", 0.81)
