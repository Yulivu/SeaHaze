import json
from types import SimpleNamespace

import pytest

from scripts import reset_p7_ledger_prepare as p7
from seahaze.reset.api import APIResult


def test_ledger_resume_is_private_and_uses_protocol(tmp_path, monkeypatch):
    items = [
        {"item_id": f"item-{i}", "messages": [
            {"role": "system", "content": "role card"},
            {"role": "user", "content": "synthetic message"},
            {"role": "user", "content": "probe"},
        ]} for i in range(2)
    ]
    source = tmp_path / "items.jsonl"
    source.write_text("".join(json.dumps(item) + "\n" for item in items))
    args = SimpleNamespace(
        execute=True, physical_gpu="0", gpu_memory_utilization=0.8, max_model_len=32768,
        items=source, expected_items=2, out=tmp_path / "out", model=tmp_path / "model",
        model_revision="revision", code_commit="commit", run_id="test",
    )
    monkeypatch.setenv("RESET_ALLOW_LOCAL_MODEL", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(p7, "ensure_gpu_headroom", lambda _gpu: None)

    class Provider:
        calls = 0
        fail = True

        def __init__(self, config):
            assert config.chat_template_kwargs == {"enable_thinking": False}
            assert config.max_num_seqs == 1

        def generate(self, jobs, *, max_new_tokens):
            assert max_new_tokens == 64 and len(jobs) == 1
            if jobs[0]["item_id"] == "synthetic-smoke":
                return [APIResult('{"action":"none","target_index":null,"ledger":[]}', 1, 10)]
            Provider.calls += 1
            if Provider.calls == 2 and Provider.fail:
                raise RuntimeError("synthetic failure")
            return [APIResult('{"action":"none","target_index":null,"ledger":[]}', 10, 10)]

    monkeypatch.setattr(p7, "VLLMTextProvider", Provider)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        p7.run(args)
    assert len(p7.completed_ledgers(args.out / "ledgers_private", items)) == 1
    before = next((args.out / "ledgers_private").glob("*.json")).read_bytes()
    Provider.fail = False
    assert p7.run(args) == 0
    records = p7.completed_ledgers(args.out / "ledgers_private", items)
    assert len(records) == 2
    assert (args.out / "ledgers_private" / "000000.0000.json").read_bytes() == before
    assert all(row["ledger"]["calls"] == 1 for row in records.values())
    assert p7.run(args) == 0


def test_broken_ledger_file_is_preserved(tmp_path):
    items = [{"item_id": "x"}]
    broken = tmp_path / "000000.0000.json"
    broken.write_text("{")
    assert p7.completed_ledgers(tmp_path, items) == {}
    record = {"item_id": "x", "ledger": {"ledger": []}}
    p7.save_ledger(tmp_path, 0, record)
    assert broken.read_text() == "{"
    assert p7.completed_ledgers(tmp_path, items) == {0: record}
    p7.save_ledger(tmp_path, 0, record)
    with pytest.raises(ValueError, match="duplicate completed ledger"):
        p7.completed_ledgers(tmp_path, items)
