from types import SimpleNamespace

import pytest

from scripts import reset_p13_attention, reset_p13_decode

torch = pytest.importorskip("torch")


class Model:
    def __init__(self):
        self.contexts = []

    def __call__(self, **kwargs):
        self.contexts.append(reset_p13_attention.STATE["spec"])
        logits = torch.tensor([[[0.0, 0.0, 1.0]]])
        return SimpleNamespace(logits=logits, past_key_values=kwargs["past_key_values"])


class Tokenizer:
    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return "".join(str(value) for value in ids)


def test_greedy_limit_and_context_cleanup():
    model = Model()
    spec = {"kind": "sa", "links": []}
    ids, text = reset_p13_decode.generate(model, Tokenizer(), {"tail_ids": [1]}, {}, set(),
                                           spec=spec, max_new=2, device="cpu")
    assert ids == [2, 2] and text == "22"
    assert model.contexts == [spec, spec] and reset_p13_attention.STATE["spec"] is None
    ids, _ = reset_p13_decode.generate(model, Tokenizer(), {"tail_ids": [1]}, {}, {2}, device="cpu")
    assert ids == [] and model.contexts[-1] is None
