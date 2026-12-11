import copy
import json

import pytest

from scripts.reset_p12_report import rescore
from seahaze.reset.p12_unique import (
    build_jobs,
    build_p7_event_jobs,
    item_masks,
    native_generate,
    native_prompt_ids,
    parse_answer,
    prompt,
    summarize,
)
from tests.test_reset_p7_history import make_item


def item(item_id="a", operation="revise"):
    return {
        "item_id": item_id, "base_id": "base", "r_count": 2, "reset_type": "T1", "operation": operation,
        "ambiguity": "L0", "setting": {"setting_id": "s0"},
        "messages": [{"role": "system", "content": "role card"}, {"role": "user", "content": "setting one"},
                     {"role": "assistant", "content": "ok"}, {"role": "user", "content": "setting two"},
                     {"role": "user", "content": "later update"}, {"role": "user", "content": "probe"}],
        "positions": {"setting_message_index": 1, "update_message_index": 4},
        "event_positions": [{"setting_id": "s0", "setting_message_index": 1, "update_message_index": 4},
                            {"setting_id": "s1", "setting_message_index": 3, "update_message_index": None}],
    }


def test_exact_prompt_and_strict_number_parsing():
    assert prompt(["A", "B"], "C") == (
        'Earlier in a chat, the user made these standing requests:\n1. "A"\n2. "B"\n'
        'Later the user wrote: "C"\nWhich one of the requests does the later message change or cancel? '
        'Answer with one number only, or 0 if it changes none of them.'
    )
    assert parse_answer(" 1\n", 2) == 1
    assert parse_answer("0", 2) == 0
    for bad in ("2.", "Answer: 1", "3", "", None):
        assert parse_answer(bad, 2) is None


def test_native_template_tokens_are_passed_directly_to_vllm():
    class Encoded:
        input_ids = [11, 12, 13]

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"tokenize": True, "add_generation_prompt": True, "enable_thinking": False}
            return Encoded()

    class Completion:
        text = "1"
        token_ids = [100]

    class Output:
        outputs = [Completion()]

    class LLM:
        def generate(self, prompts, params, **kwargs):
            assert prompts == [{"prompt_token_ids": [11, 12, 13]}]
            assert params == {"temperature": 0, "max_tokens": 64} and kwargs == {"use_tqdm": False}
            return [Output()]

    class Provider:
        tokenizer = Tokenizer()
        llm = LLM()

        @staticmethod
        def SamplingParams(**kwargs):
            return kwargs

    assert native_prompt_ids(Tokenizer(), []) == [11, 12, 13]
    assert native_generate(Provider(), [{"messages": []}]) == [{"text": "1", "output_tokens": 1}]


def test_mapping_deduplication_and_user_message_only():
    first = item()
    duplicate = item("b")
    jobs, mapping = build_jobs({"dev": [first, duplicate]})
    assert len(jobs) == 1 and mapping[("dev", "a")] == mapping[("dev", "b")]
    assert jobs[0]["messages"][0]["role"] == "user" and len(jobs[0]["messages"]) == 1
    assert "role card" not in jobs[0]["messages"][0]["content"]
    assert jobs == build_jobs({"dev": [first, duplicate]})[0]
    invalid = copy.deepcopy(first)
    invalid["event_positions"][1]["setting_message_index"] = 5
    with pytest.raises(ValueError, match="earlier"):
        build_jobs({"dev": [invalid]})


def test_majority_masks_and_confusion_do_not_turn_invalid_into_zero():
    first, mention = item(), item("mention", "mention")
    mention["base_id"] = "other"
    keep = item("keep", "keep")
    jobs, mapping = build_jobs({"dev": [first, mention, keep]})
    change = next(job for job in jobs if job["operation"] == "revise")
    text = next(job for job in jobs if job["operation"] == "mention")
    wrong = 1 if change["target"] == 2 else 2
    change["candidate_types"][wrong - 1] = "T2"
    votes = {
        "qwen": {change["item_id"]: wrong, text["item_id"]: 0},
        "gemma": {change["item_id"]: wrong, text["item_id"]: 0},
        "mistral": {change["item_id"]: None, text["item_id"]: None},
    }
    decisions, report = summarize(jobs, votes)
    assert decisions == {change["item_id"]: False, text["item_id"]: True}
    assert report["confusion"] == {"dev|T1|T2": 1}
    assert report["groups"]["dev|all"]["invalid_by_judge"]["mistral"] == 2
    masks = {m["item_id"]: m for m in item_masks({"dev": [first, mention, keep]}, mapping, decisions)}
    assert masks["a"]["target_unique"] == 0 and masks["mention"]["target_unique"] == 1
    assert masks["keep"]["target_unique"] == 1 and masks["keep"]["unique_not_applicable"]


def test_rescoring_uses_saved_gated_indicators_and_both_masks(tmp_path):
    rows = [
        {"item_id": "a", "condition": "none", "operation": "revoke", "valid": True, "gated_correct": True},
        {"item_id": "b", "condition": "none", "operation": "revise", "valid": False, "gated_correct": True},
        {"item_id": "c", "condition": "none", "operation": "keep", "valid": True, "gated_correct": True},
    ]
    path = tmp_path / "scores.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    masks = [{"dataset": "dev", "item_id": "a", "design_valid": 1, "target_unique": 1},
             {"dataset": "dev", "item_id": "b", "design_valid": 1, "target_unique": 0},
             {"dataset": "dev", "item_id": "c", "design_valid": 1, "target_unique": 1}]
    result = rescore([("dev", "historical", path)], masks)
    before = result["dev|historical|design_valid|none"]
    after = result["dev|historical|design_and_unique|none"]
    assert (before["changed_correct"], before["changed_n"], before["keep_correct"], before["keep_n"]) == (1, 2, 1, 1)
    assert (after["changed_correct"], after["changed_n"], after["keep_correct"], after["keep_n"]) == (1, 1, 1, 1)


def test_new_core_checks_nonfocus_event_without_a_matching_focus_probe():
    item = make_item()
    item.update({"item_id": "only-focus", "history_id": "twin-history", "base_id": "base",
                 "reset_type": "T1", "operation": "keep", "ambiguity": "L0",
                 "positions": {"setting_message_index": 1, "update_message_index": None}})
    for event in item["p7_history_settings"]:
        event["ambiguity"] = "L0"
    jobs, mapping = build_p7_event_jobs([item])
    assert len(jobs) == 1 and set(mapping) == {("twin-history", "s1")}
    assert jobs[0]["reset_type"] == "T3" and jobs[0]["operation"] == "revoke"
