import pytest

from scripts import reset_mistral_tokenization
from scripts import reset_noninterference_backend as module
from scripts.reset_p13_backend import Backend


def test_shares_selected_backend_model_without_reload():
    class Selected:
        model = object()
        tokenizer = object()
        model_family = "qwen"
        num_heads = 24
        full_layers = [0, 3]
        extended_heads = {0: set(range(24)), 3: set(range(24))}

        def __init__(self):
            self.model, self.tokenizer = Selected.model, Selected.tokenizer
            self.model_family, self.num_heads = Selected.model_family, Selected.num_heads
            self.full_layers, self.extended_heads = Selected.full_layers, Selected.extended_heads

    selected = Selected()
    given = module.NoninterferenceBackend.sharing_selected_model(selected)
    assert given.model is selected.model and given.tokenizer is selected.tokenizer
    assert given.num_attention_heads == 24 and given.extended_heads == selected.extended_heads


def test_three_condition_backend_uses_dynamic_heads_without_vsteer(monkeypatch):
    def fake_init(self, path):
        self.model, self.tokenizer, self.eos = "model", "tokenizer", {1}
        self.structure = {"num_attention_heads": 24}

    monkeypatch.setattr(Backend, "__init__", fake_init)
    monkeypatch.setitem(module.s16.CTX, "full_layers", [0, 3])
    backend = module.NoninterferenceBackend("weights", model_family="qwen")
    assert backend.extended_heads == {0: set(range(24)), 3: set(range(24))}
    backend.base, backend.cache, backend.rule, backend.logit_store = {}, "cache", {"action": [2]}, None
    seen = []
    monkeypatch.setattr(Backend, "generate", lambda self, condition: ("base", condition))
    monkeypatch.setattr(module.s29_methods, "_capture_spans", lambda base, rules: ("spans", rules))
    monkeypatch.setattr(module.s29_methods, "_capture_logit_store",
                        lambda model, base, spans, prefix_cache: seen.append(spans) or "store")
    monkeypatch.setattr(module.s29_methods, "_cicm_bias", lambda **kwargs: kwargs)
    monkeypatch.setattr(module.s29_methods, "_decode_cicm", lambda model, tokenizer, base, bias, eos, **kwargs: bias)
    assert backend.generate("none") == ("base", "none")
    assert backend.generate("v4-given") == ("base", "v4-given")
    first = backend.generate("CICM-extended-given")
    backend.generate("CICM-extended-given")
    assert first["heads_per_layer"] == 24 and first["rules"] == [backend.rule]
    assert len(seen) == 1
    with pytest.raises(ValueError, match="unknown"):
        backend.generate("v-steer-given-action")


def test_mistral_uses_native_message_preparation(monkeypatch):
    backend = module.NoninterferenceBackend.__new__(module.NoninterferenceBackend)
    backend.model_family, backend.model, backend.tokenizer = "mistral", "model", "tokenizer"
    messages = [{"role": "system"}, {"role": "user"}, {"role": "assistant"},
                {"role": "user"}, {"role": "assistant"}, {"role": "user"}]
    item = {"operation": "revise", "messages": messages,
            "positions": {"setting_message_index": 1, "update_message_index": 3}}
    base = {"full_ids": list(range(20)), "prefix_ids": [1],
            "message_token_spans": [(0, 1), (1, 4), (4, 5), (5, 8), (8, 9), (9, 10)]}
    calls = []
    monkeypatch.setattr(reset_mistral_tokenization, "prepare_messages",
                        lambda tokenizer, messages, **kwargs: calls.append(kwargs) or base)
    monkeypatch.setattr(module.reset_p13_positions, "given_spec", lambda *args: None)
    monkeypatch.setattr(module, "action_token_span", lambda item, prepared: (2, 4))
    from scripts.reset_p13_backend import p4
    monkeypatch.setattr(p4.s22_f_run.s21_core, "read_prefix", lambda model, ids: "cache")
    backend.prepare(item)
    assert calls == [{"target_index": None, "preserve_thinking": False}]
    assert backend.rule["action"] == [2, 3] and backend.rule["update"] == [5, 6, 7]
    assert backend.cache == "cache"
