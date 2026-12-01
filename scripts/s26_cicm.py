#!/usr/bin/env python3
"""Supplement 26 Section 6: CICM public-data evaluation."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s21_core
from scripts import s22_f_run as f
from scripts import s22_link2 as link2
from scripts.s12_screening import boot_ci

MAX_NEW = 16
FIRST = ("none", "remind-value", "remind-original")
SECOND = ("route", "b1", "L16")


def normalize(text: str) -> str:
    value = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", value).strip()


def classify(reply: str, current: str, stale: list[str], all_values: list[str]) -> str:
    text = normalize(reply)
    found = {value for value in all_values if normalize(value) and normalize(value) in text}
    if found == {current}:
        return "correct"
    if found and found <= set(stale):
        return "old"
    slot_values = {current, *stale}
    if found and not (found & slot_values):
        return "other-variable"
    return "other"


def _validate(row):
    messages = row["messages"]
    current = [
        entry
        for entry in row["value_mentions"]
        if entry["slot"] == row["slot"]
        and entry["is_current"]
        and entry["mention_kind"] == "binding_update"
    ]
    if len(current) != 1:
        return False, "current_binding_count"
    for entry in row["value_mentions"]:
        content = str(messages[int(entry["message_index"])]["content"])
        start = int(entry["char_start"])
        end = int(entry["char_end"])
        if content[start:end] != str(entry["value"]):
            return False, "mention_text_mismatch"
    return True, None


def _messages(row, condition):
    messages = [
        {"role": message["role"], "content": message["content"]}
        for message in row["messages"]
    ]
    if not messages or messages[-1]["role"] != "user" or messages[-1]["content"] != row["query"]:
        messages.append({"role": "user", "content": row["query"]})
    current = next(
        entry
        for entry in row["value_mentions"]
        if entry["slot"] == row["slot"]
        and entry["is_current"]
        and entry["mention_kind"] == "binding_update"
    )
    reminder = None
    if condition == "remind-value":
        reminder = (
            f"(Reminder: my current {row['slot_label']} is {row['current_value']}.)"
        )
    elif condition == "remind-original":
        original = str(messages[int(current["message_index"])]["content"])
        reminder = (
            f"(Reminder: my latest message about my {row['slot_label']} was: {original})"
        )
    if reminder is not None:
        messages.insert(len(messages) - 1, {"role": "user", "content": reminder})
    return messages


def _spans(prepared, row):
    old_messages = {}
    for entry in row["value_mentions"]:
        if (
            entry["role"] != "user"
            or entry["slot"] != row["slot"]
            or entry["is_current"]
        ):
            continue
        message_index = int(entry["message_index"])
        char_base = prepared["message_char_spans"][message_index][0]
        span = s16._token_span_for_char_range(
            prepared["offsets"],
            char_base + int(entry["char_start"]),
            char_base + int(entry["char_end"]),
        )
        old_messages.setdefault(message_index, set()).update(range(*span))
    old = []
    for message_index, values in sorted(old_messages.items()):
        whole = set(range(*prepared["message_token_spans"][message_index]))
        old.append((sorted(values), sorted(whole)))
    current = next(
        entry
        for entry in row["value_mentions"]
        if entry["slot"] == row["slot"]
        and entry["is_current"]
        and entry["mention_kind"] == "binding_update"
    )
    base = prepared["message_char_spans"][int(current["message_index"])][0]
    current_span = s16._token_span_for_char_range(
        prepared["offsets"],
        base + int(current["char_start"]),
        base + int(current["char_end"]),
    )
    update_span = prepared["message_token_spans"][int(current["message_index"])]
    return old, current_span, update_span


def cicm_links(old, update, shape, g, device):
    def as_t(values):
        return __import__("torch").tensor(
            sorted(values), dtype=__import__("torch").long, device=device
        )

    links = []
    update = set(update)
    for values, message in old:
        values, message = set(values), set(message)
        if not values or not values <= message or not update or message & update:
            raise ValueError("invalid CICM link span")
        keep = (message - values) if shape == "L" else set()
        links.append(
            {
                "move": as_t(values),
                "copy": as_t(keep),
                "whole": as_t(message),
                "new": as_t(update),
                "g": float(g),
                "gate": "const",
            }
        )
    return links


def _run_condition(model, tokenizer, prepared, condition, row, cache, eos):
    links = []
    pairs = []
    if condition in {"b1", "L16"}:
        old, _current, update = _spans(prepared, row)
        links = cicm_links(
            old,
            update,
            "b" if condition == "b1" else "L",
            1.0 if condition == "b1" else 16.0,
            "cuda:0",
        )
    elif condition == "route":
        old, current, _update = _spans(prepared, row)
        old_tokens = sorted({token for values, _message in old for token in values})
        if old_tokens:
            pairs = [(list(range(*current)), old_tokens)]
    ids, _first, _record = link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
        links=links,
        pairs=pairs,
        hist=None,
    )
    reply = tokenizer.decode(ids, skip_special_tokens=True)
    stale = list(row["stale_values"])
    return {
        "condition": condition,
        "classification": classify(
            reply,
            str(row["current_value"]),
            stale,
            list(row["all_controlled_values"]),
        ),
        "reply_private": reply,
        "output_token_ids_private": ids,
    }


def _summary(rows, dropped):
    output = {}
    by_condition = {}
    for row in rows:
        by_condition.setdefault(row["condition"], []).append(row)
    for condition, values in sorted(by_condition.items()):
        counts = Counter(row["classification"] for row in values)
        by_k = {}
        for k in sorted({int(row["k_overwrites"]) for row in values}):
            selected = [row for row in values if int(row["k_overwrites"]) == k]
            by_k[str(k)] = {
                "n": len(selected),
                "correct": sum(row["classification"] == "correct" for row in selected),
            }
        by_distance = {}
        for distance in sorted({str(row["stale_distance_bin"]) for row in values}):
            selected = [
                row for row in values if str(row["stale_distance_bin"]) == distance
            ]
            by_distance[distance] = {
                "n": len(selected),
                "correct": sum(row["classification"] == "correct" for row in selected),
            }
        output[condition] = {
            "n": len(values),
            "correct": counts["correct"],
            "old": counts["old"],
            "other_variable": counts["other-variable"],
            "other": counts["other"],
            "by_k_overwrites": by_k,
            "by_stale_distance": by_distance,
        }
    return {"conditions": output, "dropped": dropped}


def _differences(rows):
    by_item = defaultdict(dict)
    for row in rows:
        by_item[row["item_id"]][row["condition"]] = int(
            row["classification"] == "correct"
        )
    output = {}
    for left in ("b1", "L16"):
        for right in ("route", "remind-value", "remind-original"):
            values = [
                [pair[left] - pair[right]]
                for pair in by_item.values()
                if left in pair and right in pair
            ]
            if not values:
                output[f"{left}-{right}"] = None
                continue
            point, low, high = boot_ci(values)
            output[f"{left}-{right}"] = {
                "mean": point,
                "ci_low": low,
                "ci_high": high,
                "items": len(values),
            }
    return output


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("CICM requires CUDA_VISIBLE_DEVICES=1")
    raw_rows = list(s20.read_jsonl(args.data))
    valid = []
    dropped = Counter()
    for row in raw_rows:
        ok, reason = _validate(row)
        if ok:
            valid.append(row)
        else:
            dropped[reason] += 1
    if args.max_questions is not None:
        valid = valid[: args.max_questions]
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    existing = {}
    for path in rows_dir.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        existing[(row["item_id"], row["condition"])] = row
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    started = time.monotonic()

    def run_conditions(runtime, conditions):
        runtime_model, runtime_tokenizer = runtime
        for row in valid:
            messages = _messages(row, "none")
            base = s17._prepare_messages(
                runtime_tokenizer, messages, target_index=None, preserve_thinking=False
            )
            for condition in conditions:
                key = (row["id"], condition)
                if key in existing:
                    continue
                prepared = (
                    base
                    if condition in {"none", "route", "b1", "L16"}
                    else s17._prepare_messages(
                        runtime_tokenizer,
                        _messages(row, condition),
                        target_index=None,
                        preserve_thinking=False,
                    )
                )
                cache = s21_core.read_prefix(runtime_model, prepared["prefix_ids"])
                try:
                    result = _run_condition(
                        runtime_model,
                        runtime_tokenizer,
                        prepared,
                        condition,
                        row,
                        cache,
                        eos,
                    )
                finally:
                    del cache
                saved = {
                    "item_id": row["id"],
                    "k_overwrites": int(row["k_overwrites"]),
                    "stale_distance_bin": str(
                        row["competition"].get("same_slot_stale_distance_bin", "UNKNOWN")
                    ),
                    **result,
                }
                tmp = rows_dir / f"{row['id']}_{condition}.tmp"
                path = rows_dir / f"{row['id']}_{condition}.json"
                with tmp.open("w", encoding="utf-8") as handle:
                    os.chmod(handle.name, 0o600)
                    json.dump(saved, handle, ensure_ascii=False, separators=(",", ":"))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
                existing[key] = saved

    try:
        run_conditions((model, tokenizer), FIRST)
        first_rows = [row for key, row in existing.items() if key[1] in FIRST]
        none = [row for row in first_rows if row["condition"] == "none"]
        none_accuracy = sum(row["classification"] == "correct" for row in none) / max(len(none), 1)
        if none_accuracy < 0.95 or args.force_six:
            run_conditions((model, tokenizer), SECOND)
        second_phase = none_accuracy < 0.95 or args.force_six
        complete = len(existing) == len(valid) * (6 if second_phase else 3)
        report = {
            "phase": "S26_CICM",
            "complete": complete,
            "rows": len(existing),
            "none_accuracy": none_accuracy,
            "second_phase_run": second_phase,
            "summary": _summary(list(existing.values()), dict(dropped)),
            "differences": _differences(list(existing.values())),
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "dataset_commit": args.revision,
                "gpu": "GPU1",
                "batch_size": 1,
                "dtype": "bfloat16",
                "max_new_tokens": MAX_NEW,
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        s20.write_private_json(args.out / "s26_cicm_metrics.json", report)
        print(json.dumps(report, indent=2))
        return 0 if complete else 1
    finally:
        s21_core.reset_execution_state()
        link2.LK.update(
            on=False,
            bias=None,
            links=[],
            pairs=[],
            hist=None,
            rec=None,
            n=0,
        )
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--force-six", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
