import pytest

from seahaze.reset.update_prompts import (
    build_judge_prompt,
    build_update_prompt,
    generate_and_check,
    list_judge_acceptance,
    numbered_rules,
)


def test_update_prompt_contains_all_rules_and_categories():
    rules = ['Call me "Old".', "Reply in de.", "Start every reply with \"lum\"."]
    prompt = build_update_prompt(rules, "revise", k=2, new_value="fr", level="L1", changed=(1,))
    assert all(rule in prompt for rule in rules)
    assert "(changed earlier)" in prompt
    assert "address" in prompt and "opening word" in prompt
    assert "Do not quote the old value or the trigger phrase" in prompt
    assert "changes rule 2. The new value is: fr" in prompt


def test_levels_and_revoke_requirements():
    for level in ("L0", "L1", "L2", "L3"):
        prompt = build_update_prompt(["One"], "revoke", k=1, level=level)
        assert "cancels rule 1 and gives no replacement" in prompt
        assert "Include the new value exactly" not in prompt
    with pytest.raises(ValueError):
        build_update_prompt(["One"], "revise", k=1, new_value="x", level="L3")
    with pytest.raises(ValueError):
        build_update_prompt(["One"], "revoke", k=1, new_value="x", level="L1")


def test_two_numeric_blind_votes_and_b_is_diagnostic():
    item = {"reset_type": "T4", "operation": "revoke", "setting": {"setting_id": "x"},
            "positions": {"update_message_index": 2},
            "messages": [{"content": "Use lowercase"}, {"content": "Reply in de"},
                         {"content": "I'm tired of this."}],
            "truth_events": [{"setting_id": "x", "operation": "keep", "setting_message_index": 0},
                             {"setting_id": "y", "operation": "keep", "setting_message_index": 1}]}
    args = {"k": 1, "rules": ["a", "b"], "level": "L2", "old_value": "lowercase"}
    outcome = list_judge_acceptance(item, **args, votes={"qwen": "1", "gemma": "1"})
    assert outcome["accepted"] and outcome["b_diagnostic"] == "ambiguous_revoke"
    assert not list_judge_acceptance(item, **args,
                                     votes={"qwen": "1", "gemma": "0"})["accepted"]
    item["messages"][2]["content"] = "Stop speaking in that language."
    assert not list_judge_acceptance(item, **args,
                                     votes={"qwen": "1", "gemma": "1"})["accepted"]


def test_judge_prompt_exact_shape_and_zero_rule():
    prompt = build_judge_prompt(["Call me \"Old\".", "Reply in de."], "Update it.")
    assert prompt.startswith("Rules the user has set earlier in this chat:")
    assert "Later the user says: \"Update it.\"" in prompt
    assert "Reply 0 if it changes or cancels none" in prompt
    assert "1. Call me \"Old\"." in prompt


def test_changed_marker_is_index_based():
    assert numbered_rules(["a", "b"], (0,)) == "1. a (changed earlier)\n2. b"


def test_generation_supplies_target_but_judges_receive_only_blind_prompt():
    item = {"reset_type": "T2", "operation": "revise",
            "setting": {"setting_id": "x", "old_value": "Alex", "new_value": "Morgan"},
            "positions": {"update_message_index": 2},
            "messages": [{"content": "Call me Alex"}, {"content": "ok"}, {"content": "placeholder"}],
            "truth_events": [{"setting_id": "x", "operation": "revise", "setting_message_index": 0}]}
    seen = []
    def generator(prompt):
        assert "changes rule 1. The new value is: Morgan" in prompt
        return "Please address me as Morgan."
    def judge(prompt):
        seen.append(prompt)
        return "1"
    result, verdict = generate_and_check(item, rules=["Call me Alex"], k=1, level="L1",
                                         generator=generator, qwen_judge=judge, gemma_judge=judge)
    assert verdict["accepted"] and len(seen) == 2 and seen[0] == seen[1]
    assert "changes rule 1" not in seen[0]
    assert item["messages"][2]["content"] == "placeholder"
    assert result["messages"][2]["content"] == "Please address me as Morgan."


def test_exact_new_value_and_l0_old_quote_policy():
    item = {"reset_type": "T2", "operation": "revise",
            "setting": {"setting_id": "x", "old_value": "Alex", "new_value": "Morgan"},
            "positions": {"update_message_index": 1},
            "messages": [{"content": "Call me Alex"}, {"content": "Call me morgan, not Alex."}],
            "truth_events": [{"setting_id": "x", "operation": "revise", "setting_message_index": 0}]}
    args = {"k": 1, "rules": ["Call me Alex"], "votes": {"qwen": "1", "gemma": "1"},
            "old_value": "Alex"}
    assert "new_value_not_exact" in list_judge_acceptance(item, **args, level="L0")["lexical_rejections"]
    item["messages"][1]["content"] = "Call me Morgan, not Alex."
    assert list_judge_acceptance(item, **args, level="L0")["accepted"]
    assert "quoted_old_value" in list_judge_acceptance(item, **args, level="L1")["lexical_rejections"]
