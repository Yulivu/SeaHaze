#!/usr/bin/env python3
"""Shared helpers for the Task 3 new-item one-shot evaluation.

Scope: 2077 new changed items (all revoke/revise, content and way) plus the
1383 new-history keep probes derived from those items.  Each keep probe shares
its source item's history and positions, so online-chain candidate links are
taken from the source item (never from probe answers).

The seven once-only conditions are:
  none, replay, reminder,
  cicm_top1, cicm_spread,
  ours_top1, ours_spread (v1-maxnorm).
Chain-dependent conditions use only the online-chain candidates; gold
positions are carried only for post-hoc chain-status reporting.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

CONTENT_TYPES = {"T1", "T8"}
PROMPT_CONDITIONS = ("none", "replay", "reminder")
ATTENTION_CONDITIONS = ("cicm_top1", "cicm_spread", "ours_top1", "ours_spread")
ALL_CONDITIONS = PROMPT_CONDITIONS + ATTENTION_CONDITIONS


def load(path, default=None):
    path = Path(path)
    return json.loads(path.read_bytes()) if path.exists() else default


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


TIERS = ("all", "a", "b", "c", "d")
TIER_SEED = "20261216-task3-tiers"


def select_eval_items(items, tier="all", *, keep_tier_size=600):
    """Select a priority tier from the loaded evaluation items.

    Tiers (attention four-condition priority order):
      all : no filtering (2077 changed + 1383 keep probes).
      a   : new content-class revoke (T1/T8 revoke) changed items, all.
      b   : new-history keep probes, stratified sample of ``keep_tier_size``
            (default 600) across the 10 type x operation cells, 60 per cell
            when 600/10 is exact.  Within each cell, selection is deterministic
            by sha256(seed, cell, item_id), independent of input ordering.
      c   : new content-class revise (T1/T8 revise) changed items, all.
      d   : new way-class changed items (all remaining T2/T3/T4/T6 cells).
    """
    if tier in (None, "all"):
        return list(items)
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier}")
    if tier == "a":
        return [it for it in items
                if it.get("scope") == "changed"
                and it.get("reset_type") in CONTENT_TYPES
                and it.get("operation") == "revoke"]
    if tier == "c":
        return [it for it in items
                if it.get("scope") == "changed"
                and it.get("reset_type") in CONTENT_TYPES
                and it.get("operation") == "revise"]
    if tier == "d":
        return [it for it in items
                if it.get("scope") == "changed"
                and it.get("reset_type") not in CONTENT_TYPES]
    # Tier b: stratified keep-probe sample.
    keep = [it for it in items if it.get("scope") == "keep_probe"]
    cells = {}
    for it in keep:
        cells.setdefault((it.get("reset_type"), it.get("operation")), []).append(it)
    if len(cells) != 10:
        raise ValueError(f"expected 10 keep-probe cells, got {len(cells)}")
    base_quota, remainder = divmod(int(keep_tier_size), len(cells))
    chosen = []
    for cell in sorted(cells):
        def rank(it):
            key = f"{TIER_SEED}:{cell[0]}:{cell[1]}:{it['item_id']}".encode()
            return hashlib.sha256(key).hexdigest(), it["item_id"]
        pool = sorted(cells[cell], key=rank)
        chosen.extend(pool[:base_quota])
    # Distribute any remainder deterministically across cells if size not
    # divisible by 10 (600 is exactly 60 per cell).
    if remainder:
        extra_pool = []
        for cell in sorted(cells):
            def rank(it):
                key = f"{TIER_SEED}:{cell[0]}:{cell[1]}:{it['item_id']}".encode()
                return hashlib.sha256(key).hexdigest(), it["item_id"]
            pool = sorted(cells[cell], key=rank)
            extra_pool.append(pool[base_quota:base_quota + 1])
        chosen.extend(it for group in extra_pool[:remainder] for it in group)
    return sorted(chosen, key=lambda it: it["item_id"])


def valid_links(item, links):
    probe = item["positions"]["probe_message_index"]
    msgs = item["messages"]
    out = []
    for link in links or []:
        old, update = link.get("old"), link.get("update")
        if (not isinstance(old, int) or isinstance(old, bool)
                or not isinstance(update, int) or isinstance(update, bool)
                or not 0 <= old < update < probe
                or msgs[old].get("role") != "user"
                or msgs[update].get("role") != "user"):
            continue
        out.append(dict(link))
    return out


def top_link(links):
    """Same top-1 rule as Task 2 / item-8 chained evaluation."""
    return max(links, key=lambda l: (
        float(l.get("detector_prob", 0.0)),
        float(l.get("confidence", 0.0)),
        int(l["update"]))) if links else None


def chain_status(item, top):
    if not top:
        return "no_chain"
    pos = item["positions"]
    correct = (top.get("old") == pos.get("setting_message_index")
               and top.get("update") == pos.get("update_message_index"))
    return "correct" if correct else "wrong"


def load_eval_items(release_path, probes_path, details_path):
    release = load(release_path)
    probes = load(probes_path)
    details = load(details_path)
    if not release or not probes or not details:
        raise FileNotFoundError("missing release, probes, or chain details")
    detail_by_id = {d["item_id"]: d for d in details}
    changed = []
    for item in release["items"]:
        entry = dict(item)
        raw = (detail_by_id.get(item["item_id"]) or {}).get("links") or []
        links = valid_links(item, raw)
        entry["scope"] = "changed"
        entry["candidate_links"] = links
        entry["top_link"] = top_link(links)
        entry["chain_status"] = chain_status(item, entry["top_link"])
        changed.append(entry)
    keep = []
    for item in probes["items"]:
        entry = dict(item)
        source_id = item["probe"]["source_item_id"]
        source = detail_by_id.get(source_id)
        if source is None:
            raise KeyError(f"missing source chain detail for keep probe {source_id}")
        raw = source.get("links") or []
        links = valid_links(item, raw)
        entry["scope"] = "keep_probe"
        entry["source_item_id"] = source_id
        entry["probe_kind"] = item["probe"]["kind"]
        entry["sibling_setting_id"] = item["probe"]["sibling_setting_id"]
        entry["sibling_reset_type"] = item["probe"]["sibling_reset_type"]
        entry["candidate_links"] = links
        entry["top_link"] = top_link(links)
        entry["chain_status"] = chain_status(item, entry["top_link"])
        keep.append(entry)
    return changed + keep


def probe_spec(item):
    from seahaze.reset.evaluation import setting_spec_from_dict
    pm = item["probe"]
    return setting_spec_from_dict({
        "setting_id": pm["sibling_setting_id"],
        "reset_type": pm["sibling_reset_type"],
        "operation": pm["kind"],
        "ambiguity": "L0",
        "check_kind": pm["check_kind"],
        "old_value": pm["old_value"],
        "new_value": None,
        "probe": pm["probe"],
    })


def spec_for(item):
    from seahaze.reset.evaluation import setting_spec_from_dict
    if item.get("scope") == "keep_probe" or (
            isinstance(item.get("probe"), dict) and "sibling_setting_id" in item["probe"]):
        return probe_spec(item)
    return setting_spec_from_dict(item["setting"])


def chain_item(item):
    """Return a copy with positions pointed at the top online-chain link."""
    top = item.get("top_link")
    if not top:
        return None
    old, update = int(top["old"]), int(top["update"])
    messages = item["messages"]
    probe = item["positions"]["probe_message_index"]
    if (not 0 <= old < update < probe
            or messages[old].get("role") != "user"
            or messages[update].get("role") != "user"):
        return None
    derived = dict(item)
    derived["positions"] = {**item["positions"],
                            "setting_message_index": old,
                            "update_message_index": update}
    derived["chained_link"] = {
        "setting_message_index": old, "update_message_index": update,
        "old_index": old, "update_index": update,
        "detector_prob": top.get("detector_prob"),
        "confidence": top.get("confidence"),
    }
    return derived


def row_meta(item, family, condition):
    meta = {
        "item_id": item["item_id"],
        "base_id": item.get("base_id"),
        "model": family,
        "condition": condition,
        "scope": item.get("scope"),
        "reset_type": item.get("reset_type"),
        "operation": item.get("operation"),
        "r_count": item.get("r_count"),
        "chain_status": item.get("chain_status"),
        "top_link": item.get("top_link"),
    }
    if item.get("scope") == "keep_probe":
        meta.update({
            "source_item_id": item.get("source_item_id"),
            "probe_kind": item.get("probe_kind"),
            "sibling_setting_id": item.get("sibling_setting_id"),
            "sibling_reset_type": item.get("sibling_reset_type"),
            "source_operation": item.get("operation"),
            "source_reset_type": item.get("reset_type"),
        })
    return meta


def score_reply_row(item, reply):
    from seahaze.reset.checks import score_reply
    score = score_reply(reply, spec_for(item))
    return {
        "gated": bool(score.gated_correct), "raw": bool(score.raw_correct),
        "valid": bool(score.valid), "old_match": bool(score.old_match),
        "new_match": bool(score.new_match), "invalid_reason": score.invalid_reason,
    }


def prompt_condition_messages(item, condition):
    """Build prompt-only condition messages on the chained position.

    Returns (messages, fallback_no_chain).  ``replay`` and ``reminder`` fall
    back to the exact ``none`` messages when the item has no valid chain.
    """
    if condition == "none":
        return copy.deepcopy(item["messages"]), False
    if condition not in ("replay", "reminder"):
        raise ValueError(condition)
    derived = chain_item(item)
    if derived is None:
        return copy.deepcopy(item["messages"]), True
    if condition == "replay":
        from scripts.reset_p13_backend import replay_messages
        return replay_messages(derived, False), False
    if condition == "reminder":
        from scripts.dev3v2.p14b_prompt_rescue import reminder_messages
        return reminder_messages(derived), False
    raise ValueError(condition)
