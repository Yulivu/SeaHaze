from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from scripts.s10_run import memory_score_profile
from seahaze import s10
from seahaze.constants import SOURCE_LONGMEM_ORACLE, SOURCE_RULES
from seahaze.schema import Message, Question, Session


class CharTokenizer:
    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return SimpleNamespace(input_ids=[1 + ord(c) % 120 for c in text])

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        assert not tokenize and add_generation_prompt
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"


@pytest.mark.parametrize("source", [SOURCE_RULES, SOURCE_LONGMEM_ORACLE])
@pytest.mark.parametrize("profile", ["t_memory_full", "t_memory_amp_det"])
@pytest.mark.parametrize("empty_detection", [False, True])
def test_reduced_memory_scores_match_complete_grid(monkeypatch, source, profile, empty_detection):
    torch.manual_seed(7)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2,
                                         num_key_value_heads=2, head_dim=8)).eval()
    tokenizer = CharTokenizer()
    question = Question(
        question_id="q", source=source, question="which?", current_answer="new",
        stale_answer="old", system_prompt="system",
        old_sessions=[Session("1", "", [Message("user", "old rule")])],
        new_sessions=[Session("2", "", [Message("user", "new rule")])],
        notes={"arrangement": "modify", "phrase_p1": "old", "neutral": "neutral"},
    )
    monkeypatch.setattr(s10, "point_variants", lambda q: [q])
    original = s10.score_prefixes
    calls = []

    def score(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs, store_device="cpu")

    monkeypatch.setattr(s10, "score_prefixes", score)
    ideal = {"upd": [(1, 0)], "old": [(0, 0)]}
    det = {"upd": [], "old": []} if empty_detection else {"upd": [(1, 0)], "old": [(0, 0)]}
    full = s10.evaluate_base(model, tokenizer, question, det, controls=True, do_recall=False,
                             ideal_override=ideal)
    full_calls = len(calls)
    calls.clear()
    reduced = s10.evaluate_base(model, tokenizer, question, det, controls=True, do_recall=False,
                                ideal_override=ideal, score_profile=profile)
    keys = {"full"} | ({"amp|det|1.0"} if profile == "t_memory_amp_det" else set())
    assert set(reduced.points[0]["scores"]) == keys | (
        {"ctx|noupd_det"} if profile == "t_memory_amp_det" else set()
    )
    for key in keys:
        assert reduced.points[0]["scores"][key] == pytest.approx(full.points[0]["scores"][key], abs=1e-6)
    if source == SOURCE_RULES:
        assert reduced.info["rule_visible_margin"] == pytest.approx(full.info["rule_visible_margin"], abs=1e-6)
    assert reduced.info["score_profile"] == profile
    assert len(calls) < full_calls


def test_profile_selection_is_limited_to_t_memory():
    q = SimpleNamespace(source=SOURCE_RULES, notes={"t_variant": "natural_role"})
    assert memory_score_profile(q) == "all"
    q.notes = {"t_variant": "ledger_full"}
    assert memory_score_profile(q) == "t_memory_amp_det"
    q.notes = {"t_variant": "ledger_last8"}
    assert memory_score_profile(q) == "t_memory_full"
    q.notes = {"t_variant": "ledger_last8", "t_memory": "recursive_summary"}
    assert memory_score_profile(q) == "t_memory_full"
    q.source = "pippa"
    assert memory_score_profile(q) == "all"
