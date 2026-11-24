from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from seahaze.constants import PATCHKV_LAMBDA0
from seahaze.estimator import memory_tilde, solve_layer
from seahaze.patching import (
    Patcher,
    capture_student_layer,
    capture_teacher,
    fit_reference_patch,
    transformer_layers,
)
from seahaze.schema import Message, PatchReference


class CharacterTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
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
        max_position_embeddings=512,
    )
    return LlamaForCausalLM(config).eval()


def make_reference(text: str, kind: str) -> PatchReference:
    history = [Message("user", "the night guard rule"), Message("assistant", "noted, always")]
    request = Message("user", "list the rules")
    teacher = [Message("system", "persona"), *history, request]
    student = [Message("system", "persona"), request]
    return PatchReference(teacher, student, text, kind)


REFS = [make_reference("alpha beta gamma delta", "repeat"), make_reference("goodnight rule: say moon", "rule_demo")]


def fit(references, **kwargs):
    model = small_model()
    tokenizer = CharacterTokenizer()
    with Patcher(model) as patcher:
        result = fit_reference_patch(model, tokenizer, patcher, references, method="patchkv", **kwargs)
        patches = {layer: tensor.clone() for layer, tensor in patcher.patches.items()}
    return patches, result


def test_default_fit_matches_original_algorithm():
    """The unscaled path must equal the original per-layer loop (no row_scales, default lambda0)."""
    model = small_model()
    tokenizer = CharacterTokenizer()
    expected: dict[int, torch.Tensor] = {}
    with Patcher(model) as patcher:
        teacher = [capture_teacher(model, tokenizer, ref) for ref in REFS]
        for layer_index, _ in enumerate(transformer_layers(model)):
            keys, targets = [], []
            for ref_index, ref in enumerate(REFS):
                k, student_out = capture_student_layer(model, tokenizer, ref, layer_index)
                width = student_out.shape[-1]
                keys.append(k.reshape(-1, k.shape[-1]).float())
                teacher_rows = teacher[ref_index][layer_index].float().reshape(-1, width)
                targets.append(teacher_rows - student_out.float().reshape(-1, width))
            keys_all = torch.cat(keys)
            targets_all = torch.cat(targets)
            prior = memory_tilde(torch.zeros(64, 64), keys_all, "patchkv")
            delta = solve_layer(keys_all, targets_all, prior, lambda0=PATCHKV_LAMBDA0).delta
            patcher.add_patch(layer_index, delta)
            expected[layer_index] = delta.clone()
    actual, _ = fit(REFS)
    for layer, tensor in expected.items():
        assert torch.equal(actual[layer], tensor)


def test_explicit_defaults_are_byte_identical():
    base, _ = fit(REFS)
    explicit, _ = fit(REFS, lambda0=PATCHKV_LAMBDA0, row_scales=None)
    ones, _ = fit(REFS, row_scales=[1.0, 1.0])
    for layer in base:
        assert torch.equal(base[layer], explicit[layer])
        assert torch.equal(base[layer], ones[layer])


def test_row_scale_equals_repeating_the_reference():
    """Scale s on a reference's rows is weight s**2, i.e. the reference repeated s**2 times."""
    scaled, _ = fit(REFS, row_scales=[1.0, 2.0])
    repeated, _ = fit([REFS[0], REFS[1], REFS[1], REFS[1], REFS[1]])
    base, _ = fit(REFS)
    for layer in scaled:
        torch.testing.assert_close(scaled[layer], repeated[layer], rtol=2e-3, atol=2e-4)
    assert not torch.allclose(scaled[0], base[0])


def test_lambda_override_scales_the_ridge_only_by_its_factor():
    _, default = fit(REFS)
    _, tenth = fit(REFS, lambda0=PATCHKV_LAMBDA0 / 10)
    assert default.stats[0].lambda_value == pytest.approx(10 * tenth.stats[0].lambda_value, rel=1e-5)


def test_row_scales_length_is_checked():
    model = small_model()
    with Patcher(model) as patcher, pytest.raises(ValueError):
        fit_reference_patch(model, CharacterTokenizer(), patcher, REFS, row_scales=[1.0])
