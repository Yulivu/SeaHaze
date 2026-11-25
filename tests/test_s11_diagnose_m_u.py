from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from scripts.s11_diagnose_m_u import margin, max_difference, select_samples, uncached
from seahaze.contrast import score_prefixes, score_prefixes_independent


class CharTokenizer:
    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return SimpleNamespace(input_ids=[1 + ord(c) % 120 for c in text])


def test_diagnostic_selection_is_deterministic_and_covers_groups():
    ms, us = [], []
    for group in ("modify", "withdraw"):
        for i in range(20):
            bid = f"{group}-{i:02d}"
            us.append({"info": {"base_id": bid}, "points": [{"variant": "paraphrase-1",
                                                               "scores": {"full": [0.0, 0.0]}}]})
            ms.append({"info": {"base_id": f"{bid}-m-k0-p2"},
                       "points": [{"variant": "paraphrase-1", "arrangement": group,
                                   "scores": {"full": [float(i), 0.0]}}]})
    selected = select_samples(ms, us)
    assert [r["base_id"] for r in selected] == ["modify-19", "modify-18", "withdraw-19", "withdraw-18",
                                                 "modify-00"]


def test_uncached_candidate_rows_and_self_recheck_match_cached_scoring():
    torch.manual_seed(4)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2,
                                         num_key_value_heads=2, head_dim=8)).eval()
    tok = CharTokenizer()
    candidates = ["new", "old"]
    first = uncached(model, tok, "a test context", candidates, "{c}")
    second = uncached(model, tok, "a test context", candidates, "{c}")
    independent = score_prefixes_independent(
        model, tok, ["a test context", "a different context"], candidates, "{c}", store_device="cpu"
    )[0]
    cached = score_prefixes(model, tok, ["a test context"], candidates, "{c}", store_device="cpu")[0]
    assert max_difference(first, second, candidates) < 1e-6
    assert max_difference(first, independent, candidates) < 1e-6
    assert max_difference(first, cached, candidates) < 1e-5
    assert margin(first, candidates) == pytest.approx(margin(cached, candidates), abs=1e-5)
    second.rows["new"] = second.rows["new"].clone()
    second.rows["new"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        max_difference(first, second, candidates)
