from __future__ import annotations

from scripts import s29_newdata_generate


def test_hard_negative_prompt_preserves_original_text():
    prompt = s29_newdata_generate.HARD_NEGATIVE_PROMPT.format(rule="RULE")
    assert "mentions that instruction in passing" in prompt
    assert "RULE" in prompt


def test_semantic_prompt_contains_only_template_role():
    prompt = s29_newdata_generate.SEMANTIC_PROMPT.format(message="MESSAGE")
    assert prompt.endswith("MESSAGE")
