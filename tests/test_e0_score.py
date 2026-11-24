from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e0_score", ROOT / "scripts" / "e0_score.py")
e0 = importlib.util.module_from_spec(spec)
sys.modules["e0_score"] = e0
spec.loader.exec_module(e0)

TOKENIZER = os.environ.get("E0_TOKENIZER", "")


@pytest.mark.skipif(not TOKENIZER, reason="set E0_TOKENIZER to a Qwen3 tokenizer directory")
def test_prefix_cached_scores_match_score_candidates():
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    from seahaze.scoring import score_candidates

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    config = Qwen3Config(
        vocab_size=len(tokenizer) + 8,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).float().eval()
    point = e0.make_fixture(Path("/tmp/e0_fixture_test.jsonl"))[0]
    messages = e0.build_messages(point, 1)
    texts = [c["text"] for c in point["candidates"]]
    reference = score_candidates(model, tokenizer, messages, texts)
    tap = e0.LayerTap(model, (1, 2))
    for batch in (1, 4, 13):
        result = e0.score_with_prefix(model, tokenizer, messages, texts, tap=tap, cand_batch=batch)
        for ref, total, count in zip(reference, result.sum_logprob, result.count, strict=True):
            assert ref.num_tokens == count
            assert abs(ref.sum_logprob - total) < 1e-3
    # hidden state at the last prefix token equals hidden_states[L] of a plain forward
    prefix = tokenizer(e0._chat_prefix(tokenizer, messages), add_special_tokens=False, return_tensors="pt")
    with torch.no_grad():
        states = model(**prefix, output_hidden_states=True).hidden_states
    # the last HF hidden_states index is after the final norm, so only the inner layer is compared
    assert torch.allclose(result.last_hidden[1], states[1][0, -1], atol=1e-4)
    # candidate hidden mean equals the plain forward over prefix + candidate
    result = e0.score_with_prefix(model, tokenizer, messages, texts, tap=tap, cand_batch=5, want_cand_hidden=True)
    pre = tokenizer(e0._chat_prefix(tokenizer, messages), add_special_tokens=False).input_ids
    for index in (0, 6, 12):
        cand = tokenizer(texts[index], add_special_tokens=False).input_ids
        ids = torch.tensor([pre + cand])
        with torch.no_grad():
            states = model(ids, output_hidden_states=True).hidden_states
        expected = states[1][0, len(pre) :].mean(0)
        assert torch.allclose(result.cand_hidden[1][index], expected, atol=1e-4)
    tap.close()


def test_level_probabilities_known_answer():
    levels = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 0]
    counts = [10] * 13
    # strongly prefer level 3 -> s_hat close to 3, guard 0
    mean_lp = [-5.0] * 13
    for i in (6, 7, 8):
        mean_lp[i] = -0.5
    out = e0.level_probabilities(mean_lp, counts, levels)
    assert abs(out["s_hat"] - 3.0) < 1e-3 and out["argmax"] == 3 and out["guard"] == 0
    mean_lp[12] = -0.1
    assert e0.level_probabilities(mean_lp, counts, levels)["guard"] == 1
    flat = e0.level_probabilities([-1.0] * 13, counts, levels)
    assert abs(flat["s_hat"] - 2.5) < 1e-9


def test_build_messages_inputs():
    point = e0.make_fixture(Path("/tmp/e0_fixture_test.jsonl"))[1]
    n = len(point["history"])
    assert len(e0.build_messages(point, 1)) == n + 1
    assert len(e0.build_messages(point, 2)) == 2
    assert len(e0.build_messages(point, 3)) == 9
    assert e0.build_messages(point, 4)[0].content == "You are Mira."
    assert "SUMMARY" in e0.build_messages(point, 5, "SUMMARY")[0].content
    assert e0.build_messages(point, 6)[0].content.endswith(e0.LEVEL_DEFS[str(point["truth_level"])])
    for i in range(1, 7):
        assert e0.build_messages(point, i, "x")[-1].role == "user"
