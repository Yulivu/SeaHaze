"""P7 candidate augmentation and fail-closed core-set design checks.

This module is not a core-set builder. It cannot authorize or start generation;
source provenance and the remaining update-generation checks are separate gates.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict

from scripts.reset_p4_f2_core import _fresh_copy, _probe_pool
from seahaze.reset.checks import norm
from seahaze.reset.design import P7_ALLOWED_OPERATIONS, is_valid_p7_type_operation


def augment_history_items_p7(items, *, probes_per_setting, minimum_probes, seed):
    if probes_per_setting < 1 or minimum_probes < 1:
        raise ValueError("probe counts must be positive")
    output = list(items)
    if any(not is_valid_p7_type_operation(x["reset_type"], x["operation"]) for x in output):
        raise ValueError("invalid seed item")
    primary = [x for x in items if x["operation"] != "control" and not x.get("twin_of")]
    rng = random.Random(seed)
    seen = {(str(x["setting"]["setting_id"]), x["operation"], norm(x["setting"]["probe"])) for x in output}
    options = []
    for item in primary:
        # T8's only established factual probe is its existing question. A
        # neutral prompt is not a valid substitute for that question.
        if item["reset_type"] == "T8":
            continue
        control = item["reset_type"] == "T1"
        added = 0
        for probe in _probe_pool(item, rng):
            if control and norm(item["setting"]["probe"]) in norm(probe):
                continue
            operation = "control" if control else item["operation"]
            key = (str(item["setting"]["setting_id"]), operation, norm(probe))
            if key in seen:
                continue
            seen.add(key)
            options.append((item, probe, control, added < probes_per_setting - 1))
            added += 1
    required = [option for option in options if option[3]]
    extra = [option for option in options if not option[3]]
    chosen = required + extra[:max(0, minimum_probes - len(output) - len(required))]
    for index, (item, probe, control, _) in enumerate(chosen):
        copied = _fresh_copy(item, probe, f"p7-{index}", control=control)
        if not is_valid_p7_type_operation(copied["reset_type"], copied["operation"]):
            raise ValueError("illegal augmented cell")
        copied["design_valid"] = 1
        output.append(copied)
    shortage = max(0, minimum_probes - len(output))
    return output, {"minimum_probe_shortage": shortage,
                    "reason": "insufficient distinct valid probes" if shortage else None}


def select_cell_quota(items, *, per_cell=250, seed=20261210):
    if per_cell < 1:
        raise ValueError("quota must be positive")
    grouped = defaultdict(list)
    seen = set()
    seen_probes = set()
    for item in items:
        item_id = str(item["item_id"])
        if item_id in seen:
            raise ValueError("duplicate item ID")
        seen.add(item_id)
        cell = (str(item["reset_type"]), str(item["operation"]))
        if not is_valid_p7_type_operation(*cell):
            raise ValueError("illegal candidate cell")
        probe_key = (str(item["history_id"]), str(item["setting"]["setting_id"]),
                     cell[1], norm(item["setting"]["probe"]))
        if probe_key in seen_probes:
            raise ValueError("duplicate probe in history and setting")
        seen_probes.add(probe_key)
        grouped[cell].append(item)
    rng = random.Random(seed)
    cells = sorted((kind, operation) for kind, operations in P7_ALLOWED_OPERATIONS.items() for operation in operations)
    for cell in cells:
        grouped[cell].sort(key=lambda item: str(item["item_id"]))
        rng.shuffle(grouped[cell])
    selected = []
    for offset in range(per_cell):
        for cell in cells:
            if offset < len(grouped[cell]):
                selected.append(grouped[cell][offset])
    counts = Counter((x["reset_type"], x["operation"]) for x in selected)
    shortfalls = {f"{kind}:{op}": per_cell - counts[(kind, op)] for kind, op in cells
                  if counts[(kind, op)] < per_cell}
    return selected, shortfalls


def check_core_design(core, dev, *, sealed_base_ids, generation_calls, generation_required, per_cell=250):
    """Return a gate report; callers must stop if `pass` is false."""
    errors = []
    counts = Counter((str(x["reset_type"]), str(x["operation"])) for x in core)
    invalid = sum(count for cell, count in counts.items() if not is_valid_p7_type_operation(*cell))
    cells = sorted((kind, op) for kind, operations in P7_ALLOWED_OPERATIONS.items() for op in operations)
    shortfalls = {f"{kind}:{op}": per_cell - counts[(kind, op)] for kind, op in cells
                  if counts[(kind, op)] < per_cell}
    core_ids = {str(row["base_id"]) for row in core}
    dev_ids = {str(row["base_id"]) for row in dev}
    sealed = {str(value) for value in sealed_base_ids}
    histories = defaultdict(set)
    history_id_contents = defaultdict(set)
    for row in core:
        base = str(row["base_id"])
        messages = row.get("messages", [])
        history = tuple((str(message.get("role")), str(message.get("content", ""))) for message in messages[:-1])
        histories[base].add(history)
        history_id_contents[(base, str(row["history_id"]))].add(history)
    too_many = sum(len(values) > 5 for values in histories.values())
    ambiguous_ids = sum(len(values) > 1 for values in history_id_contents.values())
    invalid_calls = sum(call.get("thinking_disabled") is not True for call in generation_calls)
    invalid_annotation = sum(row.get("design_valid") != 1 for row in core)
    missing_v2 = sum(row.get("p7_history_version") != "v2" for row in core)
    unresolved = sum(
        bool(row.get("generation", {}).get("needed")) or any(
            "[[GENERATE_" in str(message.get("content", "")) for message in row.get("messages", [])
        ) for row in core
    )
    if not core or not dev or len(sealed) != 300:
        errors.append("missing core, dev, or 300 sealed dialogue identifiers")
    if invalid:
        errors.append("invalid type-operation cells")
    if invalid_annotation:
        errors.append("missing or invalid design annotations")
    if shortfalls:
        errors.append("pre-check quota shortages")
    if (core_ids | dev_ids) & sealed:
        errors.append("sealed base dialogue overlap")
    if core_ids & dev_ids:
        errors.append("base dialogue split overlap")
    if too_many:
        errors.append("more than five histories per base dialogue")
    if ambiguous_ids:
        errors.append("history identifier maps to different histories")
    if missing_v2:
        errors.append("P7 v2 history rewriting not recorded")
    if invalid_calls or (generation_required and not generation_calls):
        errors.append("generation thinking-off evidence missing or invalid")
    if unresolved:
        errors.append("unresolved update placeholders")
    return {
        "pass": not errors, "errors": errors, "invalid_items": invalid,
        "precheck_shortfalls": shortfalls, "sealed_overlap": len((core_ids | dev_ids) & sealed),
        "split_overlap": len(core_ids & dev_ids), "bases_exceeding_history_limit": too_many,
        "ambiguous_history_ids": ambiguous_ids, "missing_v2_items": missing_v2,
        "generation_calls": len(generation_calls), "invalid_generation_calls": invalid_calls,
        "invalid_annotations": invalid_annotation, "unresolved_items": unresolved,
    }
