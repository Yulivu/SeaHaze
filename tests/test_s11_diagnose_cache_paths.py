import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from scripts.s11_diagnose_cache_paths import compare
from tests.test_s11_diagnose_m_u import CharTokenizer


def test_compare_cache_paths_excludes_raw_content_and_matches_small_model():
    torch.manual_seed(4)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2,
                                         num_key_value_heads=2, head_dim=8)).eval()
    result = compare(model, CharTokenizer(), ["common context A", "common context B"], 1,
                     ["new", "old"], "{c}")
    assert len(result["paths"]) == 6
    assert max(path["max_logp_diff_vs_uncached"] for path in result["paths"].values()) < 1e-5
    assert result["multi_reordered_candidates_max_logp_diff"] < 1e-5
    assert "common context" not in str(result)
    assert "new" not in str(result) and "old" not in str(result)
