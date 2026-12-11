#!/usr/bin/env python3
"""Construct private dev3 items after both semantic judges and real rendering."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from scripts.reset_fresh_generate_stage import private_write
from scripts.reset_fresh_judgment_summary import merge
from scripts.reset_fresh_sample import build_rows
from seahaze.reset.checks import words
from seahaze.reset.fresh_source import load_fresh_dev3_sources


def replies_valid(row):
    """Independently check active T3/T4/T6 constraints on non-ack replies."""
    assembled, events = row["assembled"], row["events"]
    messages, positions = assembled["messages"], assembled["event_positions"]
    if len(events) != len(positions) or len(assembled["truth_events"]) != len(events):
        return False
    for event, pos, truth in zip(events, positions, assembled["truth_events"], strict=True):
        start, update = pos["setting_message_index"], pos["update_message_index"]
        if (pos["setting_id"] != event["setting_id"] or truth["setting_id"] != event["setting_id"]
                or truth["operation"] != event["operation"] or truth["setting_message_index"] != start
                or truth["update_message_index"] != update or not 0 <= start < len(messages) - 1
                or messages[start]["role"] != "user"
                or (update is not None and (not start < update < len(messages) - 1
                                             or messages[update]["role"] != "user"))):
            return False
    # Inserted acknowledgments are exempt; original assistant messages are not.
    for index in assembled["source_message_indices"]:
        message = messages[index]
        if message["role"] != "assistant":
            continue
        for event, pos in zip(events, positions, strict=True):
            kind, op = event["reset_type"], event["operation"]
            if kind not in {"T3", "T4", "T6"}:
                continue
            start, update = pos["setting_message_index"], pos["update_message_index"]
            active = index >= start + 2
            changed = update is not None and index >= update + 2
            if op == "revoke" and update is not None and index >= update:
                active = False
            if op == "revise" and update is not None and update <= index < update + 2:
                active = False
            if not active:
                continue
            text = message["content"]
            if kind == "T3":
                prefix = event["new_value"] if op == "revise" and changed else event["old_value"]
                if not isinstance(prefix, str) or not text.casefold().lstrip().startswith(prefix.casefold().strip()):
                    return False
            elif kind == "T4" and text != text.lower():
                return False
            elif kind == "T6":
                try:
                    if len(words(text)) > int(event["old_value"]):
                        return False
                except (ValueError, TypeError):
                    return False
    return True


def to_item(row):
    event, assembled, assignment = row["events"][0], row["assembled"], row["assignment"]
    position = assembled["event_positions"][0]
    check_kind = {"T1": "phrase", "T2": "name", "T3": "start", "T4": "lowercase", "T5": "language",
                  "T6": "max_words", "T7": "lacks_word", "T8": "value"}[event["reset_type"]]
    setting = {key: event[key] for key in ("setting_id", "reset_type", "operation", "ambiguity", "old_value",
                                            "new_value", "probe")}
    setting["check_kind"] = check_kind
    if event["operation"] == "control":
        setting["control_value"] = event["old_value"]
    return {"item_id": f"freshfull|{assignment['pilot_index']}|{assignment['event_seed']:016x}",
            "base_id": assignment["source_id"], "r_count": assignment["r_count"],
            "reset_type": event["reset_type"], "operation": event["operation"],
            "ambiguity": event["ambiguity"], "messages": assembled["messages"], "setting": setting,
            "positions": {**{key: position[key] for key in ("setting_message_index", "update_message_index")},
                          "probe_message_index": assembled["probe_message_index"]},
            "event_positions": assembled["event_positions"], "truth_events": assembled["truth_events"],
            "design_valid": 1, "target_unique": None, "uniqueness_status": "unknown"}


def accept(*, generation, qwen, gemma, source, ids, plan, out, tokenizers):
    if out.exists():
        raise FileExistsError("fresh full output exists")
    merged = merge(generation, qwen, gemma)
    ready = json.loads((plan / "READY_private.json").read_bytes())
    planned = json.loads((plan / "plan_private.json").read_bytes())["assignments"]
    manifest = json.loads((generation / "manifest_private.json").read_bytes())
    planned_by_id = {row["pilot_index"]: row for row in planned}
    seen = [entry["assignment"] for entry in merged["entries_private"]]
    seen += [entry["assignment"] for entry in manifest["plan_rejected"]]
    expected_cells = Counter(f"{row['reset_type']}:{row['operation']}" for row in planned)
    if (ready.get("stage") != "fresh_full_plan_only" or ready.get("primary_items") != len(planned)
            or manifest.get("stage") != "fresh_update_generation_only"
            or manifest.get("code_commit") != ready.get("code_commit")
            or ready.get("cell_targets") != dict(expected_cells)
            or len(planned_by_id) != len(planned) or len(seen) != len(planned)
            or len({row["pilot_index"] for row in seen}) != len(seen)
            or any(planned_by_id.get(row["pilot_index"]) != row for row in seen)):
        raise ValueError("fresh full assignment provenance mismatch")
    chosen = [entry for entry in merged["entries_private"] if entry["category"] == "semantic_pass_only"]
    selected = list(dict.fromkeys(entry["assignment"]["source_id"] for entry in chosen))
    sources, rejected = (load_fresh_dev3_sources(source_path=source, id_path=ids, selected_ids=selected)
                         if selected else ({}, {}))
    rows = build_rows(chosen, generation, sources, tokenizers)
    accepted, failures = [], Counter()
    for row in rows:
        if not row["template_verified"]:
            failures[row["construction_status"]] += 1
        elif not replies_valid(row):
            failures["reply_or_truth"] += 1
        else:
            accepted.append(to_item(row))
    if len({row["item_id"] for row in accepted}) != len(accepted):
        raise ValueError("duplicate accepted item")
    targets = ready["cell_targets"]
    actual = Counter(f"{row['reset_type']}:{row['operation']}" for row in accepted)
    deficits = {cell: max(0, target - actual[cell]) for cell, target in targets.items()}
    out.mkdir(mode=0o700)
    fd = os.open(out / "items_private.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        for item in accepted:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    result = {"stage": "fresh_full_automatic_checks", "attempts": merged["items"],
              "semantic_categories": merged["categories"], "template_or_reply_failures": dict(failures),
              "source_rejected": len(rejected), "accepted": len(accepted),
              "distinct_sources": len({row["base_id"] for row in accepted}), "cell_targets": targets,
              "cell_accepted": {cell: actual[cell] for cell in targets}, "cell_shortfalls": deficits,
              "quota_complete": not any(deficits.values()), "uniqueness_status": "unknown",
              "response_evaluation_complete": False}
    private_write(out / "summary_private.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("generation", "qwen", "gemma", "source", "ids", "plan", "out", "qwen-model", "gemma-model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    from transformers import AutoTokenizer

    tokenizers = {family: AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
                  for family, path in (("qwen", args.qwen_model), ("gemma", args.gemma_model))}
    result = accept(generation=args.generation, qwen=args.qwen, gemma=args.gemma, source=args.source,
                    ids=args.ids, plan=args.plan, out=args.out, tokenizers=tokenizers)
    print(json.dumps({key: result[key] for key in ("accepted", "distinct_sources", "quota_complete",
                                                   "template_or_reply_failures")}), flush=True)


if __name__ == "__main__":
    main()
