from types import SimpleNamespace

import pytest

from scripts import reset_p13_attention as adapter

torch = pytest.importorskip("torch")


def test_context_reset_and_no_link_delegation(monkeypatch):
    marker = object()
    monkeypatch.setattr(adapter.s16, "sdpa_bias_capture", lambda *args, **kwargs: marker)
    monkeypatch.setitem(adapter.s16.CTX, "full_layers", {0})
    module = SimpleNamespace(layer_idx=0)
    assert adapter.attention(module, None, None, None, None) is marker
    with adapter.use_attention({"kind": "sa", "links": []}):
        assert adapter.attention(module, None, None, None, None) is marker
        with pytest.raises(RuntimeError, match="already"):
            with adapter.use_attention({}):
                pass
    assert adapter.STATE["spec"] is None


def test_only_last_query_receives_sa_and_masks_extend(monkeypatch):
    monkeypatch.setitem(adapter.s16.CTX, "full_layers", {0})
    for key in ("sub_links", "bias", "head_bias", "capture_logit_spans", "vsteer_heads"):
        monkeypatch.setitem(adapter.s16.CTX, key, None)
    monkeypatch.setitem(adapter.s16.CTX, "capture", False)
    monkeypatch.setitem(adapter.s16.CTX, "vsteer_capture", False)
    module = SimpleNamespace(layer_idx=0, scaling=1.0)
    query = torch.zeros((1, 1, 2, 2))
    key = torch.zeros((1, 1, 6, 2))
    value = torch.arange(12, dtype=torch.float32).reshape(1, 1, 6, 2)
    spec = {"kind": "sa", "variant": "SA-1", "current": [0, 0, 0, 1, 0],
            "user": [0, 1, 1, 1, 1], "links": [{"old": [0, 1, 0, 0, 0],
                                                    "change": [0, 0, 1, 0, 0], "p": 1}]}
    with adapter.use_attention(spec):
        output, weights = adapter.attention(module, query, key, value, None)
    assert weights is None and output.shape == (1, 2, 1, 2)
    assert torch.allclose(output[0, 0, 0], value[0, 0, :5].mean(0))
    expected = torch.tensor([1 / 6, 0, 2 / 6, 1 / 6, 1 / 6, 1 / 6]) @ value[0, 0]
    assert torch.allclose(output[0, 1, 0], expected)


def test_rejects_conflicting_interventions(monkeypatch):
    monkeypatch.setitem(adapter.s16.CTX, "full_layers", {0})
    monkeypatch.setitem(adapter.s16.CTX, "bias", torch.ones(2))
    with adapter.use_attention({"kind": "spotlight"}):
        with pytest.raises(ValueError, match="combined"):
            adapter.attention(SimpleNamespace(layer_idx=0), None, None, None, None)
