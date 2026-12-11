"""Reconstruct defective dev T3 revisions without changing historical evidence."""

from __future__ import annotations

import copy
import random
from collections import defaultdict
from dataclasses import replace

from seahaze.reset.checks import norm
from seahaze.reset.construction import render_setting_text
from seahaze.reset.history_v2 import _focus_setting, _history_key, build_dev_v2, rewrite_messages
from seahaze.reset.types import ResetType
from seahaze.reset.updates import update_prompt, validate_update


def prepare_replacements(v1, v2, phrase_table, *, expected=20, seed=20261211):
    """Prepare new, unjudged candidates from verified original dev histories.

    The supplied v1 collection must be complete: it is replayed before changing
    anything, and every selected v2 history must match that replay exactly.
    Non-L0 messages remain explicit placeholders until separately generated.
    """
    v1, v2 = list(v1), list(v2)
    source = {str(row["item_id"]): row for row in v1}
    current = {str(row["item_id"]): row for row in v2}
    if len(source) != len(v1) or len(current) != len(v2):
        raise ValueError("duplicate dev item identity")
    targets = [row for row in v2 if row.get("reset_type") == "T3" and row.get("operation") == "revise"]
    if len(targets) != expected:
        raise ValueError("unexpected T3 revision count")
    replay, _ = build_dev_v2(v1)
    replay = {str(row["v1_item_id"]): row for row in replay}
    if (len(replay) != len(v1) or len(v1) != len(v2)
            or {row.get("v1_item_id") for row in v2} != set(source)):
        raise ValueError("incomplete v1-to-v2 dev mapping")
    if any(replay[row["v1_item_id"]].get(field) != row.get(field)
           for row in v2 for field in ("item_id", "messages", "setting", "positions")):
        raise ValueError("v1-to-v2 dev replay mismatch")
    groups = defaultdict(list)
    for row in v1:
        focus = _focus_setting(row)
        if focus is None:
            continue
        values = groups[_history_key(row)]
        if all((entry.setting_id, entry.setting_index, entry.update_index)
               != (focus.setting_id, focus.setting_index, focus.update_index) for entry in values):
            values.append(focus)

    selected = {str(row["item_id"]): row for row in targets}
    suffix = "|t3-reconstructed"
    ids = {item_id: item_id + suffix for item_id in selected}
    if set(ids.values()) & set(current):
        raise ValueError("replacement identity already exists")
    candidates, jobs, twin_values = [], [], {}
    for row in sorted(targets, key=lambda value: str(value["item_id"])):
        item_id = str(row["item_id"])
        old_id = row.get("v1_item_id")
        original = source.get(old_id)
        reconstructed = replay.get(old_id)
        if (original is None or reconstructed is None or reconstructed.get("item_id") != item_id
                or reconstructed.get("messages") != row.get("messages")
                or reconstructed.get("setting") != row.get("setting")
                or reconstructed.get("positions") != row.get("positions")
                or row.get("p7_history_settings") is not None):
            raise ValueError("T3 v1-to-v2 replay mismatch")
        setting = row["setting"]
        old, previous = setting.get("old_value"), setting.get("new_value")
        if not isinstance(old, str) or not norm(old) or norm(old) != norm(str(previous or "")):
            raise ValueError("T3 source is not a same-value defect")
        if row.get("ambiguity") not in {"L0", "L1", "L2"} or setting.get("ambiguity") != row["ambiguity"]:
            raise ValueError("unsupported T3 ambiguity")
        old_pos, update_pos = (row["positions"].get("setting_message_index"),
                               row["positions"].get("update_message_index"))
        messages = original["messages"]
        if (type(old_pos) is not int or type(update_pos) is not int
                or not 0 <= old_pos < update_pos < len(messages) - 1
                or messages[old_pos].get("role") != "user" or messages[update_pos].get("role") != "user"):
            raise ValueError("invalid T3 event positions")
        if messages[old_pos].get("content") != render_setting_text(ResetType.T3, old):
            raise ValueError("T3 original setting is not the recorded template")
        twin = row.get("twin_of") or row.get("twin_item_id")
        if twin and twin in selected:
            other = selected[twin]
            if (other.get("base_id") != row.get("base_id") or other["setting"].get("old_value") != old
                    or item_id not in {other.get("twin_of"), other.get("twin_item_id")}):
                raise ValueError("inconsistent T3 twins")
        anchor = min(item_id, twin) if isinstance(twin, str) else item_id
        options = sorted({str(value) for value in phrase_table["T3"] if norm(str(value))
                          and norm(old) not in norm(str(value)) and norm(str(value)) not in norm(old)})
        if not options:
            raise ValueError("no distinguishable T3 replacement")
        new = random.Random(f"{seed}:{anchor}").choice(options)
        if anchor in twin_values and twin_values[anchor] != new:
            raise ValueError("T3 twin replacements differ")
        twin_values[anchor] = new
        candidate = copy.deepcopy(row)
        candidate["item_id"] = ids[item_id]
        candidate["source_v2_item_id_private"] = item_id
        candidate["setting"]["new_value"] = new
        candidate["l0_update_text_private"] = render_setting_text(ResetType.T3, new)
        for field in ("twin_of", "twin_item_id"):
            original_twin = row.get(field)
            candidate[f"source_{field}_private"] = original_twin
            candidate[field] = ids.get(original_twin)
        candidate["replacement_external_twin"] = bool(twin and twin not in selected)
        candidate["generation"] = {"needed": row["ambiguity"] != "L0", "ambiguity": row["ambiguity"],
                                   "old_value_private": old, "new_value_private": new}
        raw_messages = copy.deepcopy(messages)
        if row["ambiguity"] == "L0":
            update = candidate["l0_update_text_private"]
            if not validate_update(candidate, update)["valid"]:
                raise ValueError("invalid canonical T3 replacement")
        else:
            update = f"[[GENERATE_T3_REPLACEMENT_{len(candidates):04d}]]"
            jobs.append({"item_id": candidate["item_id"], "messages": update_prompt(candidate)})
        raw_messages[update_pos]["content"] = update
        focus = _focus_setting(original)
        old_group = groups[_history_key(original)]
        matching = [entry for entry in old_group if (entry.setting_id, entry.setting_index, entry.update_index)
                    == (focus.setting_id, focus.setting_index, focus.update_index)]
        if len(matching) != 1:
            raise ValueError("T3 focus missing from v2 history")
        rewritten = [replace(entry, new_value=new) if entry == matching[0] else entry for entry in old_group]
        candidate["messages"] = rewrite_messages(raw_messages, rewritten)
        candidate["replacement_pending_generation"] = row["ambiguity"] != "L0"
        candidate["replacement_judges_pending"] = True
        candidates.append(candidate)
    return candidates, jobs


def resolve_replacements(candidates, generated):
    """Validate generated messages and retain the separate two-judge gate."""
    candidates = copy.deepcopy(list(candidates))
    expected = {row["item_id"] for row in candidates if row["replacement_pending_generation"]}
    if set(generated) != expected:
        raise ValueError("T3 generated replacement coverage mismatch")
    for row in candidates:
        if row["replacement_pending_generation"]:
            text = generated[row["item_id"]]
            if not isinstance(text, str) or not validate_update(row, text)["valid"]:
                raise ValueError("invalid generated T3 replacement")
            index = row["positions"]["update_message_index"]
            if not row["messages"][index]["content"].startswith("[[GENERATE_T3_REPLACEMENT_"):
                raise ValueError("missing T3 replacement placeholder")
            row["messages"][index]["content"] = text
            row["replacement_pending_generation"] = False
        if row.get("replacement_judges_pending") is not True:
            raise ValueError("T3 judge gate unexpectedly bypassed")
    return candidates
