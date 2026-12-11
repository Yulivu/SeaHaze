import json

import pytest

from scripts.reset_p7_hf_main import CONDITIONS, ensure_exclusive_start, evaluate, ledger_quality, load_rows


def make_items():
    return [
        {"item_id": "a", "base_id": "base-a", "reset_type": "T1", "operation": "revise"},
        {"item_id": "b", "base_id": "base-b", "reset_type": "T6", "operation": "revise"},
    ]


class FakeBackend:
    def __init__(self, fail_condition=None, copy_condition=None):
        self.fail_condition = fail_condition
        self.copy_condition = copy_condition
        self.calls = []
        self.item = None

    def prepare(self, item, entries, ledger):
        self.item = item["item_id"]
        assert entries == [{"synthetic": True}] and ledger == ["synthetic"]

    def generate(self, condition):
        self.calls.append((self.item, condition))
        if condition == self.fail_condition:
            raise RuntimeError("synthetic interruption")
        return [1, 2], "synthetic answer"

    def copy_none(self, condition, _item, _entries):
        return condition == self.copy_condition

    def finish_item(self):
        self.item = None


def run_fake(items, backend, directory):
    detections = {item["item_id"]: [{"synthetic": True}] for item in items}
    ledgers = {item["item_id"]: ["synthetic"] for item in items}
    evaluate(items, detections, ledgers, backend, directory, run_id="test-run", code_commit="test-code",
             check_gpu=lambda: None)


def test_fifteen_conditions_are_paired_and_resumable(tmp_path):
    items = make_items()
    backend = FakeBackend(fail_condition="v4-auto")
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        run_fake(items, backend, tmp_path)
    assert backend.calls == [("a", condition) for condition in CONDITIONS[:4]]
    before = {f: f.read_bytes() for f in tmp_path.glob("*.json")}
    assert len(before) == 3
    resumed = FakeBackend(copy_condition="VS-inf-given")
    run_fake(items, resumed, tmp_path)
    assert resumed.calls[0] == ("a", "v4-auto")
    assert all(path.read_bytes() == raw for path, raw in before.items())
    rows = load_rows(tmp_path, items, "test-run", "test-code")
    assert len(CONDITIONS) == 15 and len(rows) == 2 * len(CONDITIONS)
    assert rows[(0, "VS-inf-given")]["copied_from"] == "same_run_none_not_applicable"
    assert all(row["design_valid"] == int(index == 0) for (index, _), row in rows.items())
    assert all(row["backend"] == "huggingface" for row in rows.values())
    again = FakeBackend()
    run_fake(items, again, tmp_path)
    assert again.calls == []


def test_incomplete_private_file_is_preserved_and_prefix_is_checked(tmp_path):
    items = make_items()
    broken = tmp_path / "000000.00.0000.json"
    broken.write_text("{")
    run_fake(items, FakeBackend(), tmp_path)
    assert broken.read_text() == "{"
    assert len(load_rows(tmp_path, items, "test-run", "test-code")) == 2 * len(CONDITIONS)
    later = tmp_path / "000001.00.0000.json"
    assert json.loads(later.read_text())["item_id"] == "b"


def test_new_given_conditions_dispatch_to_frozen_backend(monkeypatch):
    from scripts import reset_p7_hf_backend

    backend = reset_p7_hf_backend.HFBackend.__new__(reset_p7_hf_backend.HFBackend)
    backend.model, backend.tokenizer, backend.base, backend.base_cache, backend.eos = (object() for _ in range(5))
    backend.selected_heads, backend.original_heads = object(), object()
    backend.full_layers, backend.structure = object(), object()
    calls = []
    monkeypatch.setattr(reset_p7_hf_backend.given, "_run_condition", lambda *args: calls.append(args) or ([1], "ok"))
    for condition in ("CICM-original-given", "InstABoost-given"):
        assert backend.generate(condition) == ([1], "ok")
        assert calls[-1][5] == condition
        assert calls[-1][-1] == 64


@pytest.mark.parametrize("field,bad", [
    ("output_token_ids_private", [1] * 65),
    ("output_token_ids_private", [True]),
    ("reply_private", None),
])
def test_resume_rejects_malformed_or_oversized_output(tmp_path, field, bad):
    items = make_items()
    run_fake(items, FakeBackend(), tmp_path)
    path = tmp_path / "000000.00.0000.json"
    row = json.loads(path.read_text())
    row[field] = bad
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="output invalid"):
        load_rows(tmp_path, items, "test-run", "test-code")


def test_exclusive_start_rejects_other_work_and_low_free(monkeypatch):
    from scripts import reset_p7_hf_main as p7

    def query(free, process):
        return lambda cmd, **kwargs: f"1000, {free}" if "--query-gpu=memory.total,memory.free" in cmd else process

    monkeypatch.setattr(p7.subprocess, "check_output", query(850, ""))
    ensure_exclusive_start("0")
    monkeypatch.setattr(p7.subprocess, "check_output", query(849, ""))
    with pytest.raises(RuntimeError, match="exclusive"):
        ensure_exclusive_start("0")
    monkeypatch.setattr(p7.subprocess, "check_output", query(900, "123"))
    with pytest.raises(RuntimeError, match="exclusive"):
        ensure_exclusive_start("0")


def test_backend_uses_64_and_frozen_version_parameters(monkeypatch):
    from scripts import reset_p7_hf_backend as mod

    monkeypatch.setattr(mod.p4.s22_f_run, "_load_runtime", lambda _: (
        object(), object(), {"num_attention_heads": 24, "num_key_value_heads": 4},
    ))
    monkeypatch.setattr(mod.s16, "_eos_ids", lambda *_: set())
    monkeypatch.setattr(mod.s12_vsteer, "_selected_heads", lambda *a, **k: {})
    monkeypatch.setitem(mod.s16.CTX, "full_layers", [0])
    monkeypatch.setattr(mod.s29_methods, "MAX_NEW", 48)
    backend = mod.HFBackend("synthetic", {"stats_private": []}, [], cicm_heads=128)
    assert mod.s29_methods.MAX_NEW == 64
    backend.base, backend.latest, backend.ledger = {}, {}, {}
    backend.base_cache = backend.latest_cache = backend.ledger_cache = object()
    backend.entries, backend.rules, backend.logit_store = [{"synthetic": True}], [{}], None
    observed = []

    def link(*args):
        observed.append(("link", args[-1]))
        return [1], "synthetic"

    def version(*args):
        observed.append(("version", args[-2], args[-1]))
        return [1], "synthetic"

    monkeypatch.setattr(mod.p4, "_run_link", link)
    monkeypatch.setattr(mod.p4, "_run_version", version)
    monkeypatch.setattr(mod.s31_version, "make_link", lambda rule, r: {"r": r})
    monkeypatch.setattr(mod.s24_replay, "_rule_link", lambda *a: {})
    monkeypatch.setattr(mod.p4, "_random_links", lambda *a, **k: [])
    monkeypatch.setattr(mod.s29_methods, "_capture_spans", lambda *a: {})
    monkeypatch.setattr(mod.s29_methods, "_capture_logit_store", lambda *a, **k: {})
    monkeypatch.setattr(mod.s29_methods, "_cicm_bias", lambda **k: k)
    monkeypatch.setattr(mod.s29_methods, "_decode_cicm", lambda *a, **k: ([1], "synthetic"))
    monkeypatch.setattr(mod.s29_methods, "_full_bias", lambda *a: {})
    monkeypatch.setattr(mod.s29_methods, "_decode_full", lambda *a: ([1], "synthetic"))

    def given(*args):
        assert args[-1] == 64
        return [1], "synthetic"

    monkeypatch.setattr(mod.given, "_run_condition", given)
    for condition in CONDITIONS:
        assert backend.generate(condition) == ([1], "synthetic")
    assert all(entry[-1] == 64 for entry in observed)
    assert all(entry[1] == 16 for entry in observed if entry[0] == "version")
    assert not backend.copy_none("v4-auto", {"operation": "revise"}, [1])
    assert backend.copy_none("v4-auto", {"operation": "revise"}, [])
    assert backend.copy_none("v4-given", {"operation": "keep", "positions": {}}, [1])
    for condition in ("CICM-original-given", "InstABoost-given"):
        assert backend.copy_none(condition, {"operation": "keep", "positions": {}}, [1])
        assert not backend.copy_none(condition, {"operation": "revise", "positions": {
            "setting_message_index": 1, "update_message_index": 3}}, [1])


def test_ledger_quality_counts_failures_and_checks_call_coverage():
    items = [{"messages": [{"role": "user"}, {"role": "assistant"}, {"role": "user"}]}]
    completed = {0: {"ledger": {"calls": 1, "failures": 1}}}
    assert ledger_quality(completed, items) == {"calls": 1, "parse_failures": 1, "items_with_parse_failures": 1}
    completed[0]["ledger"]["calls"] = 2
    with pytest.raises(ValueError, match="coverage|count"):
        ledger_quality(completed, items)
