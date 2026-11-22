from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from seahaze.patching import Patcher, transformer_layers
from seahaze.schema import Message, Question, Session
from seahaze.scoring import score_candidates
from seahaze.stages import run_stage_a


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ):
        del tokenize, add_generation_prompt, enable_thinking
        return " ".join(f"{message['role']}:{message['content']}" for message in messages) + "\nassistant:"

    def __call__(self, text, add_special_tokens=False):
        del add_special_tokens
        ids = [1 + (ord(character) % 47) for character in text]
        return type("Encoding", (), {"input_ids": ids})()


def small_model() -> LlamaForCausalLM:
    torch.manual_seed(7)
    config = LlamaConfig(
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
    )
    return LlamaForCausalLM(config).eval()


def test_zero_patch_hook_is_identity():
    model = small_model()
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.inference_mode():
        expected = model(input_ids=input_ids).logits
    with Patcher(model) as patcher:
        for index, layer in enumerate(transformer_layers(model)):
            weight = layer.mlp.down_proj.weight
            patcher.set_patch(index, torch.zeros(weight.shape, dtype=torch.float32))
        with torch.inference_mode():
            actual = model(input_ids=input_ids).logits
    assert torch.equal(actual, expected)


def test_candidate_score_token_alignment():
    model = small_model()
    tokenizer = CharacterTokenizer()
    messages = [Message("user", "state?"), Message("assistant", "ready")]
    candidate = "alpha"
    score = score_candidates(model, tokenizer, messages, [candidate])[0]
    prefix = tokenizer.apply_chat_template(
        [message.as_chat() for message in messages],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix_ids = tokenizer(prefix).input_ids
    candidate_ids = tokenizer(candidate).input_ids
    ids = torch.tensor([prefix_ids + candidate_ids])
    with torch.inference_mode():
        logits = model(ids).logits.float().log_softmax(dim=-1)
    target = ids[0, len(prefix_ids) :]
    expected = logits[0, len(prefix_ids) - 1 : -1].gather(-1, target[:, None]).sum()
    assert abs(score.sum_logprob - float(expected)) < 1e-6


def test_stage_a_smoke(tmp_path):
    model = small_model()
    tokenizer = CharacterTokenizer()
    question = Question(
        question_id="q1",
        source="knowledge_update_oracle",
        question="Where now?",
        current_answer="Boston",
        stale_answer="Seattle",
        system_prompt="You are a helpful assistant.",
        old_sessions=[
            Session(
                "s1",
                "2025/01/01",
                [Message("user", "I live in Seattle.", has_answer=True)],
            )
        ],
        new_sessions=[Session("s2", "2025/02/01", [Message("user", "I moved to Boston.")])],
    )
    summary = run_stage_a(model, tokenizer, [question], tmp_path)
    assert "knowledge_update_oracle" in summary["sources"]
    assert summary["metadata"]["commit"]
    assert summary["sources"]["knowledge_update_oracle"]["context_budget_report_only"]
    assert {"4k", "8k", "16k"} <= set(summary["sources"]["knowledge_update_oracle"]["context_budget_report_only"])
    assert (tmp_path / "stage_a_scores.csv").exists()
    note = (tmp_path / "RESULT_NOTE.md").read_text(encoding="utf-8")
    assert summary["metadata"]["commit"] in note
    assert "reference_construction" in note
    assert "default_lambda0" in note
