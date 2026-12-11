"""Build balanced-pool P7 candidates from verified, non-reserved F2 sources.

The functions here do not perform model calls or authorize a formal core set.
Generation, v2 rewriting, quota selection and all downstream gates are still
required. No reserved dialogue content is accepted by this module.
"""

from __future__ import annotations

from collections import Counter

from scripts.reset_p7_core_helpers import augment_history_items_p7
from seahaze.reset.core_p7_source import recover_sources
from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from seahaze.reset.items import build_probe_items


def build_source_candidates(source, counts, *, phrase_table, seed=20261210, histories_per_dialogue=3,
                            probes_per_setting=3, twin_fraction=0.3, per_cell=250):
    """Build one base in deterministic order, updating the running cell counts."""
    if not 1 <= histories_per_dialogue <= 5 or not 0 <= twin_fraction <= 1 or per_cell < 1:
        raise ValueError("invalid P7 history or twin allocation")
    output = []
    dropped_twins = 0
    count = 0
    for history_index in range(histories_per_dialogue):
        base = source["base_id"]
        history_id = f"{base}|p7-h{history_index}"
        candidates = build_probe_items(
            base_id=history_id, messages=source["messages"], history_tokens=source["history_tokens"],
            phrase_table=phrase_table, seed=seed + history_index, twin_fraction=twin_fraction, p7_design=True,
            p7_cell_weights={(kind, op): max(0, per_cell - counts[(kind, op)])
                             for kind, operations in P7_ALLOWED_OPERATIONS.items() for op in operations},
        )
        twins = [item for item in candidates if item.get("twin_of")]
        future_primary = histories_per_dialogue - history_index - 1
        available_twins = 5 - count - 1 - future_primary
        retained = {item["item_id"] for item in twins[:available_twins]}
        dropped_twins += len(twins) - len(retained)
        chosen = []
        for item in candidates:
            if item.get("twin_of") and item["item_id"] not in retained:
                continue
            if item.get("twin_item_id") and item["twin_item_id"] not in retained:
                item["twin_item_id"] = None
            item["base_id"] = base
            item["source_base_id"] = base
            item["set_split"] = "core"
            item["history_id"] = (
                f"{history_id}|twin|{item['setting']['setting_id']}" if item.get("twin_of") else history_id
            )
            chosen.append(item)
        count += 1 + len(retained)
        augmented, _ = augment_history_items_p7(
            chosen, probes_per_setting=probes_per_setting, minimum_probes=1, seed=seed + history_index,
        )
        output.extend(augmented)
        counts.update((item["reset_type"], item["operation"]) for item in augmented)
    if count > 5:
        raise ValueError("P7 dialogue exceeded the five-history limit")
    return output, dropped_twins


def cell_shortfalls(counts, per_cell):
    return {f"{kind}:{op}": max(0, per_cell - counts[(kind, op)])
            for kind, operations in P7_ALLOWED_OPERATIONS.items() for op in operations
            if counts[(kind, op)] < per_cell}


def build_candidates(f2_items, *, dev_base_ids, reserved_base_ids, phrase_table, seed=20261210,
                     histories_per_dialogue=3, probes_per_setting=3, twin_fraction=0.3, per_cell=250):
    sources = recover_sources(f2_items, dev_base_ids=dev_base_ids, reserved_base_ids=reserved_base_ids)
    output, counts = [], Counter()
    dropped_twins = 0
    for source in sources:
        rows, dropped = build_source_candidates(
            source, counts, phrase_table=phrase_table, seed=seed, histories_per_dialogue=histories_per_dialogue,
            probes_per_setting=probes_per_setting, twin_fraction=twin_fraction, per_cell=per_cell,
        )
        output.extend(rows)
        dropped_twins += dropped
    return output, {"source_dialogues": len(sources), "candidate_items": len(output),
                    "candidate_shortfalls": cell_shortfalls(counts, per_cell),
                    "twins_excluded_by_history_limit": dropped_twins}
