import copy

import pytest

from seahaze.reset.core_p7_checks import (
    aggregate_judges,
    combine_check_masks,
    judge_jobs,
    p12_history_masks,
    raw_base_rate_jobs,
    summarize_raw_base_rates,
)
from tests.test_reset_p7_core_helpers import item
from tests.test_reset_p7_history import make_item


def judge_items():
    first = make_item()
    first.update({"item_id": "first", "history_id": "history", "reset_type": "T1", "operation": "keep"})
    second = copy.deepcopy(first)
    second.update({"item_id": "second", "reset_type": "T3", "operation": "revoke"})
    second["messages"][-1]["content"] = "different probe"
    return [first, second]


def test_every_event_is_judged_once_and_all_history_items_require_valid_consensus():
    items = judge_items()
    jobs, mapping = judge_jobs(items)
    assert len(jobs) == 1 and mapping["first"] == mapping["second"]
    yes = [{"item_id": jobs[0]["item_id"], "score": 1.0}]
    no = [{"item_id": jobs[0]["item_id"], "score": -3.0}]
    result, report = aggregate_judges(items, jobs, mapping, yes, yes)
    assert all(row["judge_pass"] for row in result) and report["items_pass"] == 2
    result, report = aggregate_judges(items, jobs, mapping, yes, no)
    assert all(row["judge_disputed"] for row in result) and report["event_disagreements"] == 1
    result, _ = aggregate_judges(items, jobs, mapping, no, no)
    assert all(row["judge_disputed"] for row in result)
    with pytest.raises(ValueError, match="incomplete"):
        aggregate_judges(items, jobs, mapping, yes, [])
    with pytest.raises(ValueError, match="finite"):
        aggregate_judges(items, jobs, mapping, yes, [{"item_id": jobs[0]["item_id"], "score": float("nan")}])


def test_conflicting_event_and_placeholder_fail_closed():
    items = judge_items()
    items[1]["messages"][7]["content"] = "different update"
    with pytest.raises(ValueError, match="disagrees"):
        judge_jobs(items)
    items = judge_items()
    items[0]["messages"][7]["content"] = "[[GENERATE_L1_UPDATE_0]]"
    with pytest.raises(ValueError, match="unresolved"):
        judge_jobs(items)


def test_judge_prompt_does_not_reveal_operation_or_new_value():
    original = judge_items()[0]
    altered = copy.deepcopy(original)
    altered["p7_history_settings"][1]["operation"] = "mention"
    altered["p7_history_settings"][1]["new_value"] = "secret-new-value"
    original_jobs, _ = judge_jobs([original])
    altered_jobs, _ = judge_jobs([altered])
    assert original_jobs[0]["messages"] == altered_jobs[0]["messages"]
    assert "secret-new-value" not in str(altered_jobs[0]["messages"])
    assert '"operation"' not in str(altered_jobs[0]["messages"])
    altered["p7_history_settings"][1]["setting_index"] = 5
    with pytest.raises(ValueError, match="metadata"):
        judge_jobs([altered])


def test_raw_baselines_use_distinct_unmodified_sources_and_original_probe():
    rows = [item("T1", "keep", i) for i in range(2)]
    sources = [{"base_id": row["base_id"], "messages": [{"role": "system", "content": "original role"},
                                                       {"role": "user", "content": "original history"}]}
               for row in rows]
    jobs, missing = raw_base_rate_jobs(rows, sources, per_cell=2, seed=8)
    assert len(jobs) == 2 and len({job["base_id"] for job in jobs}) == 2
    assert "T1:keep" not in missing and len(missing) == 26
    assert all(job["messages"][:-1] == sources[int(job["base_id"].split("-")[-1])]["messages"] for job in jobs)
    assert all(job["messages"][-1]["content"] == "synthetic trigger" for job in jobs)
    for job in jobs:
        job["setting"].update({"reset_type": "T1", "ambiguity": "L0", "check_kind": "phrase"})
    responses = [{"item_id": job["item_id"], "status": "ok", "response_text_private": "old"} for job in jobs]
    _, report = summarize_raw_base_rates(jobs, responses, minimum_per_cell=2)
    assert report["cells"]["T1:keep"]["n"] == 2 and report["cells"]["T1:keep"]["flagged"]
    assert not report["sample_complete"]
    with pytest.raises(ValueError, match="coverage"):
        summarize_raw_base_rates(jobs, responses[:1])
    responses[0]["status"] = "failed"
    with pytest.raises(ValueError, match="status"):
        summarize_raw_base_rates(jobs, responses)


def test_combined_checks_never_treat_an_incomplete_base_rate_as_a_pass():
    rows = [item("T1", "keep", i) for i in range(3)]
    votes = [{"item_id": row["item_id"], "judge_pass": True} for row in rows]
    unique = [{"item_id": row["item_id"], "target_unique": True} for row in rows]
    base_report = {"cells": {"T1:keep": {"flagged": False, "sample_shortfall": 1}}}
    masks, report = combine_check_masks(rows, votes, base_report, uniqueness_results=unique, minimum_per_cell=2)
    assert all(mask["through_checks"] is None for mask in masks) and report["unknown"] == 3
    assert report["postcheck_shortfalls"]["T1:keep"] == 2 and report["continue_despite_postcheck_shortfalls"]
    base_report["cells"]["T1:keep"]["sample_shortfall"] = 0
    masks, _ = combine_check_masks(rows, votes, base_report, uniqueness_results=unique, minimum_per_cell=2)
    assert all(mask["through_checks"] is True for mask in masks)
    unique[0]["target_unique"] = False
    masks, _ = combine_check_masks(rows, votes, base_report, uniqueness_results=unique, minimum_per_cell=2)
    assert masks[0]["through_checks"] is False and masks[1]["through_checks"] is True
    base_report["cells"]["T1:keep"]["flagged"] = True
    masks, _ = combine_check_masks(rows, votes, base_report, uniqueness_results=unique, minimum_per_cell=2)
    assert all(mask["through_checks"] is False for mask in masks) and len(masks) == len(rows)


def test_p12_checks_every_history_event_and_requires_coverage():
    items = judge_items()
    _, mapping = judge_jobs(items)
    event = mapping["first"][0]
    assert all(row["target_unique"] for row in p12_history_masks(items, mapping, {event: True}))
    assert not any(row["target_unique"] for row in p12_history_masks(items, mapping, {event: False}))
    with pytest.raises(ValueError, match="incomplete"):
        p12_history_masks(items, mapping, {})


def test_no_uniqueness_mode_keeps_it_unknown_without_skipping_other_checks():
    rows = [item("T1", "keep", i) for i in range(2)]
    votes = [{"item_id": row["item_id"], "judge_pass": i == 0} for i, row in enumerate(rows)]
    base = {"cells": {"T1:keep": {"flagged": False, "sample_shortfall": 0}}}
    masks, report = combine_check_masks(rows, votes, base, uniqueness_results=None, minimum_per_cell=1)
    assert [row["target_unique"] for row in masks] == [None, None]
    assert [row["through_checks"] for row in masks] == [True, False]
    assert report["uniqueness_applied"] is False
    base["cells"]["T1:keep"]["sample_shortfall"] = 1
    masks, _ = combine_check_masks(rows, votes, base, uniqueness_results=None, minimum_per_cell=1)
    assert [row["through_checks"] for row in masks] == [None, False]
