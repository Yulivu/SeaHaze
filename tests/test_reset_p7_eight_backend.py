import math

import pytest

from scripts import reset_p7_eight_backend as mod


def test_eight_conditions_and_action_v4_parameters(monkeypatch):
    assert len(mod.CONDITIONS) == 8
    backend = mod.EightBackend.__new__(mod.EightBackend)
    backend.model, backend.tokenizer, backend.base_cache, backend.eos = (object() for _ in range(4))
    backend.base = {"message_token_spans": [(1, 7), (8, 10)]}
    backend.rule = {"rule_index": 0, "update_index": 1, "msg": list(range(1, 7)),
                    "action": [4, 5, 6], "update": [8, 9]}
    observed = {}
    monkeypatch.setattr(mod.s31_version, "make_link", lambda rule, ratio: observed.update(
        rule=rule, ratio=ratio) or {"synthetic": True})
    monkeypatch.setattr(mod.p4, "_run_version", lambda *args: observed.update(args=args) or ([1], "ok"))
    assert backend.generate("v4-given") == ([1], "ok")
    assert observed["rule"]["action"] == [4, 5, 6]
    assert observed["ratio"] == math.exp(4)
    assert observed["args"][-2:] == (16, 256)


def test_given_conditions_copy_only_nonchanges():
    for condition in mod.CONDITIONS[2:]:
        assert mod.EightBackend.copy_none(condition, {"operation": "keep"})
        assert not mod.EightBackend.copy_none(condition, {"operation": "revoke"})
    assert not mod.EightBackend.copy_none("none", {"operation": "keep"})
    backend = mod.EightBackend.__new__(mod.EightBackend)
    backend.rule = None
    with pytest.raises(ValueError, match="requires"):
        backend.generate("v4-given")


def test_vsteer_uses_current_action_not_whole_message(monkeypatch):
    backend = mod.EightBackend.__new__(mod.EightBackend)
    backend.model, backend.tokenizer, backend.eos, backend.selected_heads = (object() for _ in range(4))
    backend.base = {"full_ids": list(range(12))}
    backend.rule = {"msg": list(range(1, 7)), "action": [4, 5, 6], "update": [8, 9]}
    monkeypatch.setattr(mod.s12_vsteer, "_span_mask", lambda size, start, end: (size, start, end))
    observed = {}
    monkeypatch.setattr(mod.s12_vsteer, "_vsteer_generate", lambda *args: observed.update(args=args) or ([1], "ok"))
    assert backend.generate("v-steer-given-action") == ([1], "ok")
    assert observed["args"][4:6] == ((12, 8, 10), (12, 4, 7))
    assert observed["args"][-1] == 256


def test_new_baselines_use_recorded_current_rule(monkeypatch):
    backend = mod.EightBackend.__new__(mod.EightBackend)
    backend.model, backend.tokenizer, backend.base_cache, backend.eos = (object() for _ in range(4))
    backend.base = {"full_ids": list(range(12))}
    backend.rule = {"rule_index": 0, "update_index": 1, "msg": list(range(1, 7)),
                    "action": [4, 5, 6], "update": [8, 9]}
    backend.original_heads = {0: {1}}
    backend.full_layers = [0]
    backend.logit_store = None
    observed = {}
    monkeypatch.setattr(mod.s29_methods, "_capture_spans", lambda prepared, rules:
                        observed.update(rules=rules) or "spans")
    monkeypatch.setattr(mod.s29_methods, "_capture_logit_store", lambda *a, **kw: "store")
    monkeypatch.setattr(mod.s29_methods, "_cicm_bias", lambda **kw: observed.update(cicm=kw) or "bias")
    monkeypatch.setattr(mod.s29_methods, "_decode_cicm", lambda *a, **kw: ([1], "ok"))
    assert backend.generate("CICM-original-given") == ([1], "ok")
    assert observed["rules"][0]["action"] == [4, 5, 6]
    assert observed["cicm"]["selected_heads"] == {0: {1}}
    assert observed["cicm"]["multiplier"] == 8
    monkeypatch.setattr(mod.s29_methods, "_full_bias", lambda prepared, rules, multiplier:
                        observed.update(insta=(rules, multiplier)) or "bias")
    monkeypatch.setattr(mod.s29_methods, "_decode_full", lambda *a: ([2], "ok"))
    assert backend.generate("InstABoost-given") == ([2], "ok")
    assert observed["insta"] == ([backend.rule], 15)
