import copy

import pytest

from seahaze.reset.core3_hard_gates import audit, shared_ack


def dataset():
    pool = [f"Acknowledgment {i}." for i in range(10)]
    candidates, votes = [], {}
    for op in ("keep", "revoke", "revise", "mention"):
        for index, _ack in enumerate(pool):
            event_id = f"{op}-{index}"
            ack = shared_ack(event_id, "setting", pool)
            event = {"setting_id": event_id, "operation": op, "reset_type": "T3" if op == "revise" else "T2",
                     "old_value": "old", "new_value": "new" if op == "revise" else None,
                     "metadata": {"mention_cue": "earlier setting"}}
            messages = [{"role": "system", "content": "role"}, {"role": "user", "content": "setting"},
                        {"role": "assistant", "content": ack}]
            update, results = None, {}
            if op != "keep":
                text = "the earlier setting remains" if op == "mention" else "new" if op == "revise" else "stop"
                update = len(messages)
                messages.extend([{"role": "user", "content": text},
                                 {"role": "assistant", "content": shared_ack(event_id, "update", pool)}])
                results[event_id] = {"success": True, "text_private": text}
            messages.append({"role": "user", "content": "probe"})
            assembled = {"messages": messages, "event_positions": [{"setting_id": event_id,
                         "setting_message_index": 1, "update_message_index": update}],
                         "probe_message_index": len(messages) - 1}
            candidates.append({"events": [event], "assembled": assembled, "event_results": results})
            if op == "revoke":
                votes[event_id] = {"qwen": True, "gemma": True}
    return candidates, pool, votes


def test_shared_gate_checks_policy_not_pilot_sample_frequency():
    rows, pool, votes = dataset()
    result = audit(rows, pool, votes)
    assert result["passed"] is True
    assert result["shared_acknowledgments_observed"] < 10
    assert audit(rows[:-1], pool, votes)["passed"]
    with pytest.raises(ValueError):
        audit(rows, pool[:9], votes)


def test_each_hard_check_fails_closed():
    rows, pool, votes = dataset()
    bad = copy.deepcopy(rows)
    bad[10]["events"][0]["new_value"] = "replacement"
    assert audit(bad, pool, votes)["failures"]["revoke_no_new_value"] == 1
    bad = copy.deepcopy(rows)
    bad[10]["assembled"]["messages"][3]["content"] = "Stop, say another name instead."
    bad[10]["event_results"]["revoke-0"]["text_private"] = "Stop, say another name instead."
    assert audit(bad, pool, votes)["failures"]["revoke_no_new_value"] == 1
    missing = copy.deepcopy(votes)
    del missing["revoke-0"]
    assert audit(rows, pool, missing)["failures"]["revoke_no_new_value"] == 1
    bad = copy.deepcopy(rows)
    bad[30]["events"][0]["metadata"]["mention_cue"] = "specified missing cue"
    assert audit(bad, pool, votes)["failures"]["mention_cue"] == 1
    bad = copy.deepcopy(rows)
    bad[20]["events"][0]["new_value"] = "OLD"
    assert audit(bad, pool, votes)["failures"]["revise_values_distinct"] == 1
    bad = copy.deepcopy(rows)
    assembled = bad[20]["assembled"]
    assembled["messages"].insert(-1, {"role": "assistant", "content": "a premature trigger"})
    assembled["probe_message_index"] += 1
    assert audit(bad, pool, votes)["failures"]["t3_first_trigger"] == 1
    bad = copy.deepcopy(rows)
    bad[0]["assembled"]["messages"][2]["content"] = "operation-specific acknowledgment"
    failures = audit(bad, pool, votes)["failures"]
    assert failures["ack_outside_shared_pool"] == 1 and failures["ack_selection_policy"] == 1


def test_in_catalog_but_operation_specific_ack_is_rejected():
    rows, pool, votes = dataset()
    current = rows[0]["assembled"]["messages"][2]["content"]
    rows[0]["assembled"]["messages"][2]["content"] = next(x for x in pool if x != current)
    assert audit(rows, pool, votes)["failures"]["ack_selection_policy"] == 1


def test_missing_cells_and_unverifiable_update_do_not_pass():
    rows, pool, votes = dataset()
    result = audit(rows[:10], pool, votes)
    assert not result["passed"] and result["missing_check_coverage"]
    rows[30]["event_results"]["mention-0"]["text_private"] = "different from assembled"
    with pytest.raises(ValueError, match="provenance"):
        audit(rows, pool, votes)
