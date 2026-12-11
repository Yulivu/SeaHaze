#!/usr/bin/env python3
"""Recheck fresh accepted items against unmodified source and actual templates."""

from __future__ import annotations

import argparse
import copy
import json
import os
import uuid
from collections import Counter
from pathlib import Path

from scripts.reset_fresh_generate_stage import private_write
from seahaze.reset.api import add_latest_instruction
from seahaze.reset.design import p7_design_valid
from seahaze.reset.fresh_source import load_fresh_dev3_sources
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.revision_values import revision_value_status


def original_messages(item):
    messages, events, truth = item["messages"], item["event_positions"], item["truth_events"]
    if (not isinstance(messages, list) or not messages or item["r_count"] != len(events)
            or len(events) != len(truth) or item["positions"]["probe_message_index"] != len(messages) - 1):
        raise ValueError("invalid fresh event coverage")
    inserted = set()
    for event, expected in zip(events, truth, strict=True):
        if any(event.get(k) != expected.get(k) for k in
               ("setting_id", "setting_message_index", "update_message_index")):
            raise ValueError("fresh truth position mismatch")
        for key in ("setting_message_index", "update_message_index"):
            index = event[key]
            if index is None:
                continue
            if (type(index) is not int or not 0 <= index < len(messages) - 2
                    or index in inserted or index + 1 in inserted
                    or messages[index]["role"] != "user" or messages[index + 1]["role"] != "assistant"):
                raise ValueError("invalid fresh event insertion")
            inserted.update((index, index + 1))
    if (not events or events[0]["setting_id"] != item["setting"]["setting_id"]
            or truth[0]["operation"] != item["operation"]
            or any(events[0][key] != item["positions"][key]
                   for key in ("setting_message_index", "update_message_index"))):
        raise ValueError("fresh target position mismatch")
    return [message for index, message in enumerate(messages[:-1]) if index not in inserted]


def exact_template(tokenizer, messages):
    """Use precisely the kwargs of the vLLM behavior runner, with canaries."""
    markers = [f"FRESHINPUT{uuid.uuid4().hex}END" for _ in messages]
    canaries = [{"role": row["role"], "content": marker}
                for row, marker in zip(messages, markers, strict=True)]
    kwargs = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    rendered = tokenizer.apply_chat_template(copy.deepcopy(messages), **kwargs)
    control = tokenizer.apply_chat_template(canaries, **kwargs)
    if not isinstance(rendered, str) or not isinstance(control, str):
        return False
    parts, cursor = [], 0
    for marker, message in zip(markers, messages, strict=True):
        if marker in rendered or control.count(marker) != 1:
            return False
        index = control.find(marker, cursor)
        if index < 0:
            return False
        parts.extend((control[cursor:index], message["content"]))
        cursor = index + len(marker)
    parts.append(control[cursor:])
    return "".join(parts) == rendered


def checked(items, sources, tokenizers):
    if set(tokenizers) != {"qwen", "gemma"} or len({item["item_id"] for item in items}) != len(items):
        raise ValueError("invalid tokenizer or item coverage")
    accepted, rejected = [], Counter()
    for item in items:
        require_resolved_histories([item])
        if not p7_design_valid(item) or revision_value_status(item) not in {"not_applicable", "different"}:
            rejected["design"] += 1
        elif item["base_id"] not in sources or original_messages(item) != sources[item["base_id"]]:
            rejected["source_changed"] += 1
        else:
            try:
                matched = all(exact_template(tokenizer, messages)
                              for tokenizer in tokenizers.values()
                              for messages in (item["messages"], add_latest_instruction(item["messages"])))
            except Exception:
                matched = False
            if not matched:
                rejected["actual_template"] += 1
            else:
                accepted.append(item)
    return accepted, dict(rejected)


def run(*, initial, source, ids, out, tokenizers, commit):
    if out.exists():
        raise FileExistsError("strict fresh output already exists")
    summary = json.loads((initial / "summary_private.json").read_bytes())
    items = [json.loads(line) for line in (initial / "items_private.jsonl").read_bytes().splitlines()]
    if summary.get("stage") != "fresh_full_automatic_checks" or summary.get("accepted") != len(items):
        raise ValueError("initial fresh acceptance incomplete")
    selected = list(dict.fromkeys(row["base_id"] for row in items))
    sources, rejected = load_fresh_dev3_sources(source_path=source, id_path=ids, selected_ids=selected)
    accepted, failures = checked(items, sources, tokenizers)
    cells = Counter(f"{item['reset_type']}:{item['operation']}" for item in accepted)
    targets = summary["cell_targets"]
    shortfalls = {key: max(0, target - cells[key]) for key, target in targets.items()}
    out.mkdir(mode=0o700)
    fd = os.open(out / "items_private.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        for item in accepted:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    result = {"stage": "fresh_strict_source_gate", "code_commit": commit, "input_items": len(items),
              "accepted": len(accepted), "distinct_sources": len({item['base_id'] for item in accepted}),
              "source_rejected": len(rejected), "rejected": failures,
              "r_counts": dict(Counter(str(item["r_count"]) for item in accepted)),
              "operations": dict(Counter(item["operation"] for item in accepted)),
              "cell_targets": targets, "cell_accepted": {key: cells[key] for key in targets},
              "cell_shortfalls": shortfalls, "quota_complete": not any(shortfalls.values()),
              "uniqueness_status": "unknown"}
    private_write(out / "summary_private.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("initial", "source", "ids", "out", "qwen-model", "gemma-model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    from transformers import AutoTokenizer

    tokenizers = {family: AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
                  for family, path in (("qwen", args.qwen_model), ("gemma", args.gemma_model))}
    result = run(initial=args.initial, source=args.source, ids=args.ids, out=args.out,
                 tokenizers=tokenizers, commit=args.commit)
    print(json.dumps({key: result[key] for key in ("accepted", "distinct_sources", "rejected", "r_counts",
                                                   "operations", "quota_complete")}), flush=True)


if __name__ == "__main__":
    main()
