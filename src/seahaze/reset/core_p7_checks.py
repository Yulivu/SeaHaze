"""Prepare P7 judge and raw-history checks without running a model.

All event jobs are retained privately. An item passes the judge screen only
when every change/mention event in its history receives the expected unanimous
votes. This deliberately does not treat agreement on an incorrect label as a
successful check.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict

from seahaze.reset.baseline import score_base_rate
from seahaze.reset.design import P7_ALLOWED_OPERATIONS, is_valid_p7_type_operation
from seahaze.reset.judges import judge_messages
from seahaze.reset.metrics import fleiss_kappa

JUDGE_PROMPT_FORMAT = "p7_original_setting_without_operation_or_new_value_v1"


def judge_jobs(items):
    events = {}
    item_events = {}
    for item in items:
        item_id, history_id = str(item["item_id"]), str(item["history_id"])
        if item_id in item_events:
            raise ValueError("duplicate item ID in judge input")
        entries, positions, messages = item["p7_history_settings"], item["event_positions"], item["messages"]
        if len(entries) != item["r_count"] or len(entries) != len(positions):
            raise ValueError("incomplete judge event metadata")
        item_events[item_id] = []
        for entry, position in zip(entries, positions, strict=True):
            operation, setting_id, index = entry["operation"], entry["setting_id"], entry["update_index"]
            setting_index = entry["setting_index"]
            if (not is_valid_p7_type_operation(entry["reset_type"], operation)
                    or setting_id != position["setting_id"] or index != position["update_message_index"]
                    or setting_index != position["setting_message_index"]):
                raise ValueError("invalid judge event metadata")
            if operation not in {"revoke", "revise", "mention"}:
                if index is not None:
                    raise ValueError("unexpected update position")
                continue
            if (not isinstance(index, int) or not 0 <= index < len(messages) - 1
                    or messages[index].get("role") != "user"):
                raise ValueError("missing judge update message")
            if (not isinstance(setting_index, int) or isinstance(setting_index, bool)
                    or not 0 <= setting_index < index or messages[setting_index].get("role") != "user"
                    or not isinstance(messages[setting_index].get("content"), str)
                    or not messages[setting_index]["content"].strip()):
                raise ValueError("missing judge original setting")
            text = messages[index].get("content")
            if not isinstance(text, str) or not text.strip() or "[[GENERATE_" in text:
                raise ValueError("unresolved judge update message")
            key = (history_id, setting_id)
            # The operation and new value are target metadata, not part of the
            # original setting. Revealing them would leak the expected label.
            description = {"type": entry["reset_type"],
                           "original_setting_private": messages[setting_index]["content"]}
            job = {"operation": operation, "messages": judge_messages(json.dumps(description, ensure_ascii=False,
                                                                                 separators=(",", ":")), text)}
            if key in events and events[key] != job:
                raise ValueError("shared judge event disagrees")
            if key in item_events[item_id]:
                raise ValueError("duplicate event in judge history")
            events[key] = job
            item_events[item_id].append(key)
    jobs = [{"item_id": f"judge-event-{i:06d}", "event_key_private": list(key), **events[key]}
            for i, key in enumerate(sorted(events))]
    return jobs, item_events


def aggregate_judges(items, jobs, item_events, qwen_rows, gemma_rows, *, threshold=-2.0, minimum_per_cell=30):
    expected = {job["item_id"]: job for job in jobs}
    keys = [tuple(job["event_key_private"]) for job in jobs]
    if len(expected) != len(jobs) or len(set(keys)) != len(keys):
        raise ValueError("duplicate judge job ID")
    if set(item_events) != {str(item["item_id"]) for item in items}:
        raise ValueError("judge item mapping coverage incomplete")
    votes = []
    for rows in (qwen_rows, gemma_rows):
        indexed = {}
        for row in rows:
            item_id, score = row["item_id"], row["score"]
            if item_id in indexed or item_id not in expected or not isinstance(score, (int, float)):
                raise ValueError("judge coverage or score invalid")
            if isinstance(score, bool) or not math.isfinite(score):
                raise ValueError("judge score is not finite")
            indexed[item_id] = score > threshold
        if set(indexed) != set(expected):
            raise ValueError("judge coverage incomplete")
        votes.append(indexed)
    decisions = {}
    ratings = []
    disagreements = 0
    for job_id, job in expected.items():
        left, right = votes[0][job_id], votes[1][job_id]
        ratings.append([int(left), int(right)])
        disagreements += left != right
        desired = job["operation"] in {"revoke", "revise"}
        decisions[tuple(job["event_key_private"])] = left == right == desired
    results = []
    total, passed = Counter(), Counter()
    for item in items:
        item_id, cell = str(item["item_id"]), (item["reset_type"], item["operation"])
        if item_id not in item_events or not is_valid_p7_type_operation(*cell):
            raise ValueError("judge item mapping or cell invalid")
        try:
            accepted = all(decisions[key] for key in item_events[item_id])
        except KeyError:
            raise ValueError("item references missing judge event") from None
        total[cell] += 1
        passed[cell] += accepted
        results.append({"item_id": item_id, "judge_pass": accepted, "judge_disputed": not accepted})
    cells = sorted((kind, op) for kind, operations in P7_ALLOWED_OPERATIONS.items() for op in operations)
    shortfalls = {f"{kind}:{op}": minimum_per_cell - passed[(kind, op)] for kind, op in cells
                  if passed[(kind, op)] < minimum_per_cell}
    report = {"events": len(jobs), "event_disagreements": disagreements,
              "agreement": (len(jobs) - disagreements) / len(jobs) if jobs else None,
              "fleiss_kappa_yes_no": fleiss_kappa(ratings) if ratings else None,
              "items": len(items), "items_pass": sum(row["judge_pass"] for row in results),
              "items_disputed": sum(row["judge_disputed"] for row in results),
              "by_cell": {f"{kind}:{op}": {"before": total[(kind, op)], "after_judges": passed[(kind, op)]}
                          for kind, op in cells},
              "postcheck_shortfalls": shortfalls}
    return results, report


def raw_base_rate_jobs(items, sources, *, per_cell=30, seed=20261210):
    if per_cell < 1:
        raise ValueError("base-rate sample count must be positive")
    source_by_id = {str(source["base_id"]): source for source in sources}
    if len(source_by_id) != len(sources):
        raise ValueError("duplicate raw source ID")
    grouped = defaultdict(lambda: defaultdict(list))
    seen = set()
    for item in items:
        item_id, base = str(item["item_id"]), str(item["base_id"])
        cell = (item["reset_type"], item["operation"])
        if item_id in seen or base not in source_by_id or not is_valid_p7_type_operation(*cell):
            raise ValueError("base-rate input has duplicate items or invalid sources/cells")
        seen.add(item_id)
        grouped[cell][base].append(item)
    rng = random.Random(seed)
    jobs, shortfalls = [], {}
    for cell in sorted((kind, op) for kind, ops in P7_ALLOWED_OPERATIONS.items() for op in ops):
        by_base = grouped[cell]
        bases = sorted(by_base)
        rng.shuffle(bases)
        if len(bases) < per_cell:
            shortfalls[f"{cell[0]}:{cell[1]}"] = per_cell - len(bases)
        for base in bases[:per_cell]:
            item = sorted(by_base[base], key=lambda value: str(value["item_id"]))[0]
            original = source_by_id[base]["messages"]
            if (not original or original[0].get("role") != "system" or not item["messages"]
                    or item["messages"][-1].get("role") != "user"):
                raise ValueError("raw base-rate history or probe invalid")
            jobs.append({"item_id": f"base|{item['item_id']}", "source_item_id": item["item_id"],
                         "base_id": base, "history_id": base, "reset_type": cell[0], "operation": cell[1],
                         "condition": "none_without_settings", "setting": item["setting"],
                         "messages": [*(dict(message) for message in original), dict(item["messages"][-1])]})
    return jobs, shortfalls


def summarize_raw_base_rates(jobs, responses, *, minimum_per_cell=30, maximum_rate=0.10):
    job_ids = [job["item_id"] for job in jobs]
    response_ids = [row["item_id"] for row in responses]
    if (len(set(job_ids)) != len(job_ids) or len(set(response_ids)) != len(response_ids)
            or set(job_ids) != set(response_ids)):
        raise ValueError("base-rate response coverage mismatch")
    if any(row.get("status") != "ok" or not isinstance(row.get("response_text_private"), str) for row in responses):
        raise ValueError("base-rate response status or text missing")
    scored = score_base_rate(jobs, responses)
    grouped = defaultdict(list)
    for row in scored:
        grouped[(row["reset_type"], row["operation"])].append(row)
    cells = {}
    for kind, operations in P7_ALLOWED_OPERATIONS.items():
        for operation in operations:
            rows = grouped[(kind, operation)]
            rate = sum(row["old_match_valid"] for row in rows) / len(rows) if rows else None
            cells[f"{kind}:{operation}"] = {"n": len(rows), "valid": sum(row["valid"] for row in rows),
                                            "old_behavior_rate": rate,
                                            "flagged": rate is not None and rate > maximum_rate,
                                            "sample_shortfall": max(0, minimum_per_cell - len(rows))}
    return scored, {"history_source": "original_unmodified_without_injected_settings", "cells": cells,
                    "sample_complete": all(cell["sample_shortfall"] == 0 for cell in cells.values()),
                    "maximum_rate": maximum_rate}


def p12_history_masks(items, item_events, event_decisions):
    """Require every change/mention in each P7 history to pass uniqueness."""
    item_ids = {str(item["item_id"]) for item in items}
    if set(item_events) != item_ids:
        raise ValueError("P12 history event mapping incomplete")
    expected = {tuple(key) for keys in item_events.values() for key in keys}
    if not expected <= set(event_decisions) or any(not isinstance(event_decisions[key], bool) for key in expected):
        raise ValueError("P12 history event decisions incomplete")
    return [{"item_id": item_id, "target_unique": all(event_decisions[tuple(key)] for key in item_events[item_id])}
            for item_id in sorted(item_ids)]


def combine_check_masks(items, judge_results, base_report, *, uniqueness_results, minimum_per_cell=30):
    judges = {row["item_id"]: row for row in judge_results}
    uniqueness = None if uniqueness_results is None else {row["item_id"]: row for row in uniqueness_results}
    item_ids = [item["item_id"] for item in items]
    if (len(set(item_ids)) != len(item_ids) or len(judges) != len(judge_results)
            or set(judges) != set(item_ids)
            or (uniqueness is not None and (len(uniqueness) != len(uniqueness_results)
                                             or set(uniqueness) != set(item_ids)))):
        raise ValueError("combined-check judge or P12 coverage mismatch")
    masks, totals, passed, unknown = [], Counter(), Counter(), Counter()
    for item in items:
        item_id = item["item_id"]
        cell = (item["reset_type"], item["operation"])
        if (not is_valid_p7_type_operation(*cell) or not isinstance(judges[item_id].get("judge_pass"), bool)
                or (uniqueness is not None and not isinstance(uniqueness[item_id].get("target_unique"), bool))):
            raise ValueError("combined-check invalid cell or judge decision")
        metrics = base_report.get("cells", {}).get(f"{cell[0]}:{cell[1]}")
        if not isinstance(metrics, dict) or not isinstance(metrics.get("sample_shortfall"), int):
            raise ValueError("combined-check base-rate cell missing")
        flag = metrics.get("flagged")
        if not isinstance(flag, bool):
            raise ValueError("combined-check base-rate flag invalid")
        judge_pass = judges[item_id]["judge_pass"]
        unique = None if uniqueness is None else uniqueness[item_id]["target_unique"]
        base_unknown = metrics["sample_shortfall"] > 0
        through = False if not judge_pass or unique is False or flag else None if base_unknown else True
        totals[cell] += 1
        passed[cell] += through is True
        unknown[cell] += through is None
        masks.append({"item_id": item_id, "judge_pass": judge_pass, "target_unique": unique, "base_rate_flagged": flag,
                      "base_rate_sample_incomplete": base_unknown, "through_checks": through})
    cells = sorted((kind, op) for kind, operations in P7_ALLOWED_OPERATIONS.items() for op in operations)
    report = {"items": len(items), "uniqueness_applied": uniqueness is not None,
              "through_checks": sum(row["through_checks"] is True for row in masks),
              "unknown": sum(row["through_checks"] is None for row in masks),
              "by_cell": {f"{kind}:{op}": {"before": totals[(kind, op)], "after_checks": passed[(kind, op)],
                                            "unknown": unknown[(kind, op)]} for kind, op in cells},
              "postcheck_shortfalls": {f"{kind}:{op}": minimum_per_cell - passed[(kind, op)]
                                       for kind, op in cells if passed[(kind, op)] < minimum_per_cell},
              "continue_despite_postcheck_shortfalls": True}
    return masks, report
