import pytest
import torch

from scripts.s29_methods import _cicm_bias


@pytest.mark.parametrize("heads", [24, 32])
def test_cicm_bias_uses_model_head_count_on_cpu(monkeypatch, heads):
    zeros = torch.zeros

    def cpu_zeros(*args, **kwargs):
        kwargs["device"] = "cpu"
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", cpu_zeros)
    prepared = {"full_ids": list(range(10)), "message_token_spans": [(0, 1), (4, 6)]}
    rules = [{"update_index": 1, "action": [2, 3]}]
    store = {0: {"p0": {"current": torch.full((heads,), 3.0), "old": torch.ones(heads)}}}
    result = _cicm_bias(prepared=prepared, rules=rules, logit_store=store, multiplier=8,
                        selected_heads={0: {0, heads - 1}}, full_layers=[0], heads_per_layer=heads)[0]
    assert result.shape == (heads, 10)
    assert result[0, 2:6].tolist() == [-3.0, -3.0, 3.0, 3.0]
    assert torch.equal(result[0], result[-1])
    assert result[1:-1].count_nonzero().item() == 0


def test_cicm_rejects_captured_head_count_mismatch(monkeypatch):
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: zeros(*args, **{**kwargs, "device": "cpu"}))
    with pytest.raises(ValueError, match="captured logits"):
        _cicm_bias(prepared={"full_ids": [0] * 10, "message_token_spans": [(0, 1), (4, 6)]},
                   rules=[{"update_index": 1, "action": [2, 3]}],
                   logit_store={0: {"p0": {"current": torch.ones(24), "old": torch.ones(24)}}},
                   multiplier=8, selected_heads={0: {0}}, full_layers=[0], heads_per_layer=32)
