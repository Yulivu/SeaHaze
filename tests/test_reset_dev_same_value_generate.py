import pytest

from scripts import reset_dev_repair_generate as generation
from scripts import reset_dev_same_value_generate as runner
from tests.test_reset_dev_repair_generate import provider, requests


def test_retry_prompts_change_without_removing_constraints():
    item = requests(1)[0]["item_private"]
    previous = [{"failure_reason": "old_present", "text_private": "synthetic"}]
    first = runner.prompt_for_attempt(item, previous)
    second = runner.prompt_for_attempt(item, previous * 2)
    assert first != second
    assert all("Old value" in prompt[-1]["content"] for prompt in (first, second))


def test_new_prompt_variants_do_not_bypass_three_failure_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(generation, "native_prompt_ids", lambda *args: [1, 2])
    calls = []

    def generate(_provider, batch):
        calls.append(batch)
        return [{"text": "old", "output_tokens": 1} for _ in batch]

    monkeypatch.setattr(generation, "native_generate", generate)
    with pytest.raises(RuntimeError, match="three identical"):
        generation.fill(requests(1), provider(), tmp_path, batch_items=1, check_gpu=lambda: None,
                        prompt_builder=runner.prompt_for_attempt)
    assert len(calls) == 3
    assert calls[1] != calls[2]
