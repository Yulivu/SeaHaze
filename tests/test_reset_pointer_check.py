from seahaze.reset.pointer_check import acceptance_failure, type_word_failure


def item(update, reset_type="T2", new="Quartzfall", old="Brindlespire", events=None):
    return {"operation": "revise", "reset_type": reset_type, "r_count": 4,
            "setting": {"setting_id": "target", "new_value": new, "old_value": old,
                        "probe": "Hello", "metadata": {}},
            "positions": {"setting_message_index": 1, "update_message_index": 3},
            "truth_events": events or [
                {"setting_id": "target", "operation": "revise",
                 "setting_message_index": 1, "update_message_index": 3}],
            "messages": [{"role": "system", "content": "s"},
                         {"role": "user", "content": "When I greet you, call me \"Brindlespire\"."},
                         {"role": "assistant", "content": "Okay."},
                         {"role": "user", "content": update},
                         {"role": "assistant", "content": "Got it."}]}


def test_type_word_must_match_target_type():
    assert type_word_failure(item("Update the name to Quartzfall.")) is None
    assert type_word_failure(item("Update the name to Quartzfall.", "T5")) == "type_word_mismatch"
    assert type_word_failure(item("Reply in de.", "T5")) is None


def test_unnamed_value_requires_one_accepting_agreement():
    assert acceptance_failure(item("Please update the setting to Quartzfall.")) is None

    ambiguous = item("Please update the setting.", events=[
        {"setting_id": "target", "operation": "revise", "setting_message_index": 1,
         "update_message_index": 3},
        {"setting_id": "other", "operation": "keep", "setting_message_index": 1,
         "update_message_index": None}])
    ambiguous["messages"][1]["content"] = "Call me Quartzfall."
    assert acceptance_failure(ambiguous) == "ambiguous_or_missing_target"

    missing = item("Please update the setting.", new="Inventedlookalike")
    assert acceptance_failure(missing) == "ambiguous_or_missing_target"
