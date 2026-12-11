from pathlib import Path

from scripts.reset_p7_build_candidates import build_candidates
from scripts.reset_p7_core_build import validate_candidate_pool
from scripts.reset_p7_core_finalize import finalize_core
from seahaze.reset.core_p7_checks import aggregate_judges, judge_jobs
from seahaze.reset.core_p7_updates import collect_requests, resolve_items
from seahaze.reset.p12_unique import build_p7_event_jobs
from seahaze.reset.phrases import load_phrase_table
from seahaze.reset.updates import validate_update
from tests.test_reset_p7_core_source import synthetic_candidate


def test_synthetic_pipeline_handles_all_history_events_without_unsafe_shortcuts():
    original, _ = synthetic_candidate()
    f2_items = []
    for index in range(80):
        item = dict(original)
        item["base_id"] = item["source_base_id"] = f"base-{index:03d}"
        f2_items.append(item)
    reserved = {f"reserved-{i}" for i in range(300)}
    candidates, _ = build_candidates(
        f2_items, dev_base_ids={"dev"}, reserved_base_ids=reserved,
        phrase_table=load_phrase_table(Path("data/reset/phrase_table_draft_v1.json")),
        seed=21, histories_per_dialogue=3, probes_per_setting=3, per_cell=2,
    )
    pool = validate_candidate_pool(candidates, {item["base_id"] for item in f2_items}, reserved, {"dev"}, per_cell=2)
    assert pool["pass"]
    requests = collect_requests(candidates)
    results = {}
    for key, request in requests.items():
        setting = request["setting"]
        text = str(setting.get("new_value") or "") if setting["operation"] == "revise" else "zzqx"
        valid = bool(validate_update(request, text)["valid"])
        results[key] = {"success": valid, "text_private": text if valid else None,
                        "attempts_private": [{"text_private": text, "valid": valid, "thinking_disabled": True}]}
    resolved, report = resolve_items(candidates, requests, results)
    calls = [attempt for result in results.values() for attempt in result["attempts_private"]]
    core, gate = finalize_core(resolved, dev_ids={"dev"}, reserved_ids=reserved, calls=calls,
                               generation_required=True, per_cell=2, seed=21)
    assert report["required_updates"] == len(requests)
    assert gate["pass"] and len(core) == 54
    jobs, mapping = judge_jobs(resolved)
    p12_jobs, p12_events = build_p7_event_jobs(resolved)
    assert set(p12_events) == {tuple(job["event_key_private"]) for job in jobs}
    assert len(p12_jobs) > 0
    positive = [{"item_id": job["item_id"], "score": 1 if job["operation"] != "mention" else -3} for job in jobs]
    decisions, judge_report = aggregate_judges(core, jobs, {item["item_id"]: mapping[item["item_id"]] for item in core},
                                              positive, positive, minimum_per_cell=1)
    assert len(decisions) == len(core) and judge_report["events"] == len(jobs)
    assert judge_report["items_pass"] == len(core)
