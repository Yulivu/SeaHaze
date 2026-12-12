import pytest

from scripts import reset_dev3_given_backend as given
from scripts.reset_p13_backend import Backend


def test_exact_requested_conditions():
    assert given.CONDITIONS == ("none", "v4-given", "v-steer-given-action", "CICM-extended-given",
                                "SA-1", "SA-2", "SA-3", "replay-update")
    calibration = given.synthetic_calibration()
    assert len(calibration) == 3
    assert all(len(row["messages"][0]["content"]) > 64 for row in calibration)


def test_vsteer_and_cicm_use_same_model_and_given_spans(monkeypatch):
    backend = given.GivenBackend.__new__(given.GivenBackend)
    backend.model, backend.tokenizer, backend.cache, backend.eos = "model", "tokenizer", "cache", {1}
    backend.base = {"full_ids": [0] * 10}
    backend.rule = {"update": [4, 5], "action": [2, 3]}
    backend.selected_heads, backend.full_layers, backend.extended_heads = {1: [0]}, [1], {1: {0}}
    backend.num_attention_heads = 32
    backend.logit_store = None
    calls = []
    monkeypatch.setattr(given.s12_vsteer, "_span_mask", lambda length, start, end: (length, start, end))
    monkeypatch.setattr(given.s12_vsteer, "_vsteer_generate", lambda *args: calls.append(args) or ([2], "ok"))
    monkeypatch.setattr(given.s29_methods, "_capture_spans", lambda base, rules: "spans")
    monkeypatch.setattr(given.s29_methods, "_capture_logit_store",
                        lambda model, base, spans, prefix_cache: (model, prefix_cache))
    monkeypatch.setattr(given.s29_methods, "_cicm_bias", lambda **kwargs: kwargs)
    monkeypatch.setattr(given.s29_methods, "_decode_cicm",
                        lambda *args, **kwargs: calls.append((args, kwargs)) or ([3], "yes"))
    monkeypatch.setattr(Backend, "generate", lambda self, condition: ([4], condition))

    assert backend.generate("v-steer-given-action") == ([2], "ok")
    assert calls[0][0] == "model" and calls[0][4:6] == ((10, 4, 6), (10, 2, 4))
    assert backend.generate("CICM-extended-given") == ([3], "yes")
    args, kwargs = calls[1]
    assert args[0] == "model" and args[3]["logit_store"] == ("model", "cache")
    assert args[3]["heads_per_layer"] == 32
    assert kwargs == {"base_cache": "cache", "last_only": False}
    for condition in ("none", "v4-given", "SA-1", "SA-2", "SA-3", "replay-update"):
        assert backend.generate(condition) == ([4], condition)
    with pytest.raises(ValueError):
        backend.generate("SpotLight-0.1")
