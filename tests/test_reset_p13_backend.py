import pytest

from scripts import reset_p13_backend as backend


def sample():
    return {"operation": "revise", "positions": {"setting_message_index": 1, "update_message_index": 3},
            "messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "rule"},
                         {"role": "assistant", "content": "ok"}, {"role": "user", "content": "update"},
                         {"role": "assistant", "content": "ok"}, {"role": "user", "content": "question"}]}


def test_exact_replay_modifies_only_last_message():
    item = sample()
    original = item["messages"][-1]["content"]
    one = backend.replay_messages(item, False)
    both = backend.replay_messages(item, True)
    assert one[-1]["content"] == '(Earlier I told you: "update")\nquestion'
    assert both[-1]["content"] == '(Earlier I said: "rule" and later: "update")\nquestion'
    assert item["messages"][-1]["content"] == original and one[:-1] == item["messages"][:-1]
    item["positions"]["update_message_index"] = 5
    with pytest.raises(ValueError, match="replay"):
        backend.replay_messages(item, False)


def test_conditions_dispatch_recorded_variants(monkeypatch):
    instance = backend.Backend.__new__(backend.Backend)
    instance.item, instance.base, instance.cache = sample(), {}, object()
    instance.model, instance.tokenizer, instance.eos = object(), object(), set()
    instance.rule = {"action": [1], "update": [2]}
    specs = []
    monkeypatch.setattr(backend.reset_p13_positions, "given_spec",
                        lambda item, prepared, variant, **kw:
                        {"kind": "sa", "variant": variant, **kw, "links": [{"change": [True]}]})
    monkeypatch.setattr(backend.reset_p13_decode, "generate",
                        lambda *args, **kw: specs.append(kw.get("spec")) or ([1], "answer"))
    monkeypatch.setattr(backend.s31_version, "make_link", lambda *args: "link")
    monkeypatch.setattr(backend.s24_replay, "_rule_link", lambda *args: "link")
    monkeypatch.setattr(backend.p4, "_run_version", lambda *args: ([1], "answer"))
    monkeypatch.setattr(backend.p4, "_run_link", lambda *args: ([1], "answer"))
    monkeypatch.setattr(backend.p4.s17, "_prepare_messages", lambda *args, **kwargs:
                        {"full_ids": [1], "prefix_ids": [1]})
    monkeypatch.setattr(backend.p4.s22_f_run.s21_core, "read_prefix", lambda *args: "cache")
    for condition in backend.CONDITIONS:
        assert instance.generate(condition) == ([1], "answer")
    assert specs[0] is None
    assert [s["variant"] for s in specs[1:4]] == ["SA-1", "SA-2", "SA-3"]
    assert [s["psi"] for s in specs[4:8]] == [0.1, 0.2, 0.3, 0.4]
    assert [s["fixed_target"] for s in specs[8:10]] == [0.1, 0.3]
