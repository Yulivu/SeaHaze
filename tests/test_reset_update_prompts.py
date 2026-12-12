from seahaze.reset.update_prompts import build_judge_prompt, build_update_prompt, numbered_rules


def test_update_prompt_contains_all_rules_and_categories():
    rules = ['Call me "Old".', "Reply in de.", "Start every reply with \"lum\"."]
    prompt = build_update_prompt(rules, "revise", changed=(1,))
    assert all(rule in prompt for rule in rules)
    assert "(changed earlier)" in prompt
    assert "address" in prompt and "opening phrase" in prompt
    assert "Do not quote the old value or the rule's trigger text" in prompt


def test_judge_prompt_exact_shape_and_zero_rule():
    prompt = build_judge_prompt(["Call me \"Old\".", "Reply in de."], "Update it.")
    assert prompt.startswith("Rules the user has set earlier in this chat:")
    assert "Later the user says: \"Update it.\"" in prompt
    assert "Reply 0 if it changes or cancels none" in prompt
    assert "1. Call me \"Old\"." in prompt


def test_changed_marker_is_index_based():
    assert numbered_rules(["a", "b"], (0,)) == "1. a (changed earlier)\n2. b"
