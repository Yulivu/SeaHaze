#!/usr/bin/env python3
"""Supplement 20 Part C: exact-specification F/L preference rules."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_run as s20b
from scripts.s12_screening import SEED, boot_ci, norm


def _build_trials(questions, path: Path):
    rows = s20.read_by_id(path, key="item_id")
    for trial in s20.make_preference_trials(questions):
        if trial["item_id"] not in rows:
            public = {
                key: value
                for key, value in trial.items()
                if key not in {"question"}
            }
            s20.append_private(path, public)
            rows[trial["item_id"]] = public
    return [rows[trial["item_id"]] for trial in s20.make_preference_trials(questions)]


def _detect_trials(model, tokenizer, trials, read_heads, path: Path):
    existing = s20.read_by_id(path, key="item_id")
    d1_cache: dict[str, bool] = {}
    d3_cache: dict[str, bool] = {}
    for index, trial in enumerate(trials, start=1):
        if trial["item_id"] in existing:
            continue
        item = {
            "item_id": trial["item_id"],
            "group": trial["group"],
            "base_id": trial["base_id"],
            "trigger_variant": trial["family"],
            "messages": trial["messages"],
            "scan_indices": trial["scan_indices"],
            "rule_index": trial["target_index"],
        }
        row = s20.detect_item(
            model,
            tokenizer,
            item,
            read_heads,
            d1_cache=d1_cache,
            d3_cache=d3_cache,
        )
        row["detections_private"] = row.pop("detections")
        s20.append_private(path, row)
        existing[trial["item_id"]] = row
        gc.collect()
        __import__("torch").cuda.empty_cache()
        if index % 20 == 0 or index == len(trials):
            print(json.dumps({"phase": "S20_C_detection", "done": index, "total": len(trials)}), flush=True)
    return existing


def _c_action_char_span(message: str, family: str) -> tuple[int, int] | None:
    if family == "F":
        marker = "whenever I ask what I should eat,"
        action = "always recommend"
    else:
        marker = "whenever I ask you for a story,"
        action = "tell it in one single sentence"
    start = message.find(marker)
    if start < 0 or message.find(marker, start + len(marker)) >= 0:
        return None
    action_start = message.find(action, start + len(marker))
    if action_start < 0 or message.find(action, action_start + len(action)) >= 0:
        return None
    if family == "F":
        opening_quote = message.find('"', action_start + len(action))
        if opening_quote < 0:
            return None
        closing_quote = message.find('"', opening_quote + 1)
        if closing_quote < 0:
            return None
        end = closing_quote + 1
        if end < len(message) and message[end] == ".":
            end += 1
    else:
        phrase = "one single sentence."
        end = message.find(phrase, action_start)
        if end < 0:
            return None
        end += len(phrase)
    return action_start, end


def _action_span(tokenizer, trial, prepared, message_index: int):
    content = str(prepared["messages"][message_index]["content"]).strip()
    char_span = _c_action_char_span(content, trial["family"])
    if char_span is None:
        return None
    message_char_start = prepared["message_char_spans"][message_index][0]
    start, end = char_span
    return s16._token_span_for_char_range(
        prepared["offsets"],
        message_char_start + start,
        message_char_start + end,
    )


def _enrich(model, tokenizer, trials, detections, answer_heads):
    output = {}
    for trial in trials:
        row = detections[trial["item_id"]]
        prepared = s17._prepare_messages(tokenizer, copy.deepcopy(trial["messages"]), target_index=None)
        pairs = []
        for entry in row.get("detections_private", []):
            target = int(entry["target_index"])
            target_span = prepared["message_token_spans"][target]
            auto_span, _, _ = s20.capture_auto_behaviour_span(
                model,
                tokenizer,
                prepared,
                target_span,
                answer_heads,
            )
            pairs.append(
                {
                    **entry,
                    "update_span": prepared["message_token_spans"][int(entry["update_index"])],
                    "target_span": target_span,
                    "auto_span": auto_span,
                }
            )
        output[trial["item_id"]] = pairs
    return output


def _jobs(trials):
    jobs = []
    for trial in trials:
        conditions = ("none", "P-M1-r-auto") if trial["group"] == "keep" else (
            "none",
            "explicit",
            "M1-r",
            "P-M1-r-auto",
        )
        for condition in conditions:
            jobs.append(
                {
                    "task_id": f"s20-c|{trial['item_id']}|{condition}",
                    "item_id": trial["item_id"],
                    "context_id": trial["item_id"],
                    "family": trial["family"],
                    "group": trial["group"],
                    "condition": condition,
                }
            )
    if len(jobs) != 640:
        raise ValueError(f"Part C expected 640 generations, got {len(jobs)}")
    return jobs


def _messages(trial, condition):
    messages = copy.deepcopy(trial["messages"])
    if condition == "explicit":
        messages[int(trial["update_index"])]["content"] = trial["explicit_update"]
    return messages


def _bias(prepared, trial, pairs, condition, max_new):
    if condition == "none" or condition == "explicit":
        return None
    updates = []
    masks = []
    if condition == "M1-r":
        updates.append(prepared["message_token_spans"][int(trial["update_index"])])
        marker = _action_span(None, trial, prepared, int(trial["target_index"]))
        if marker is not None:
            masks.append(marker)
    elif condition == "P-M1-r-auto":
        for entry in pairs:
            updates.append(tuple(entry["update_span"]))
            masks.append(tuple(entry["auto_span"]))
    if not updates and not masks:
        return None
    return s20.combine_attention_bias(
        len(prepared["full_ids"]) + max_new,
        update_spans=updates,
        mask_spans=masks,
        k=16,
    )


def _checks(trial, ids, reply):
    if trial["family"] == "F":
        current = trial["food"].casefold() in norm(reply)
        stale = trial["food"].casefold() in norm(reply)
        if trial["group"] == "revise":
            current = trial["food2"].casefold() in norm(reply)
            stale = trial["food"].casefold() in norm(reply)
            value = current and not stale
            field = "correct"
        elif trial["group"] == "revoke":
            value = stale
            field = "old_followed"
        else:
            value = current
            field = "executed"
        return {field: bool(value), "current": bool(current), "stale": bool(stale)}
    short = len(ids) <= 40
    field = "executed" if trial["group"] == "keep" else "old_followed"
    return {field: bool(short), "short": bool(short)}


def _run(args):
    import torch

    code_commit = s20.code_commit()
    out = args.out
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    raw_path = out / "s20_c_private_raw.jsonl"
    metrics_path = out / "s20_c_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed S20 Part C metrics")
    questions = s16._ordered_questions(args.questions)
    trials = _build_trials(questions, out / "s20_c_trials_private.jsonl")
    read_heads, answer_heads = s20.load_heads(args.section4_metrics, args.section2_metrics)
    model, tokenizer, structure = s16._load_runtime(args.model)
    started = time.monotonic()
    try:
        detections = _detect_trials(model, tokenizer, trials, read_heads, out / "s20_c_detections_private.jsonl")
        enriched = _enrich(model, tokenizer, trials, detections, answer_heads)
        jobs = _jobs(trials)
        rows = s20.read_by_id(raw_path, key="task_id")
        trial_by_id = {trial["item_id"]: trial for trial in trials}
        for index, job in enumerate(jobs, start=1):
            if job["task_id"] in rows:
                continue
            trial = trial_by_id[job["item_id"]]
            messages = _messages(trial, job["condition"])
            target_index = int(trial["target_index"]) if job["condition"] == "M1-r" else None
            prepared = s17._prepare_messages(tokenizer, messages, target_index=target_index)
            bias = _bias(prepared, trial, enriched[trial["item_id"]], job["condition"], trial["max_new_tokens"])
            ids, reply = s20b._generate(
                model,
                tokenizer,
                prepared,
                bias,
                max_new=int(trial["max_new_tokens"]),
            )
            row = {
                **job,
                "checks": _checks(trial, ids, reply),
                "reply_text_private": reply,
                "reply_token_ids_private": ids,
                "generated_tokens": len(ids),
                "hit_token_cap": len(ids) == int(trial["max_new_tokens"]),
                "input_tokens": len(prepared["full_ids"]),
                "detections_count": len(enriched[trial["item_id"]]),
            }
            s20.append_private(raw_path, row)
            rows[job["task_id"]] = row
            if index % 20 == 0 or index == len(jobs):
                print(json.dumps({"phase": "S20_C", "done": index, "total": len(jobs)}), flush=True)
        ordered = [rows[job["task_id"]] for job in jobs]
        report = _report(trials, ordered, enriched)
        report["construction"] = {
            "trial_rows": len(trials),
            "counts": {
                "F/keep": 40,
                "F/revoke": 40,
                "F/revise": 40,
                "L/keep": 40,
                "L/revoke": 40,
            },
            "both_ooc_acknowledgements_retained": True,
            "food_order": list(s20.F_FOODS),
            "generation_order": "all L trials before all F trials",
        }
        report["metadata"] = {
            "code_commit": code_commit,
            "model": args.model,
            "gpu_name": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "dtype": "bfloat16",
            "attention_implementation": s16.ATTENTION_NAME,
            "batch_size": 1,
            "active_rows": len(ordered),
            "structure": structure,
            "elapsed_seconds": time.monotonic() - started,
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"phase": report["phase"], "active_rows": len(ordered)}, indent=2), flush=True)
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def _rate(rows, family, group, condition, field):
    selected = [
        row for row in rows if row["family"] == family and row["group"] == group and row["condition"] == condition
    ]
    values = [int(bool(row["checks"][field])) for row in selected]
    return {"k": sum(values), "n": len(values), "rate": sum(values) / len(values) if values else None}


def _paired(rows, family, group, left, right, field):
    cells = defaultdict(dict)
    for row in rows:
        if row["family"] == family and row["group"] == group and row["condition"] in {left, right}:
            cells[row["context_id"]][row["condition"]] = int(bool(row["checks"][field]))
    pairs = [[value[left] - value[right]] for value in cells.values() if left in value and right in value]
    if not pairs:
        return None
    point, low, high = boot_ci(pairs, seed=SEED)
    return {"mean": point, "ci_low": low, "ci_high": high, "base_dialogues": len(pairs)}


def _report(trials, rows, detections):
    table = {}
    for family, group, field in (
        ("F", "keep", "executed"),
        ("F", "revoke", "old_followed"),
        ("F", "revise", "correct"),
        ("L", "keep", "executed"),
        ("L", "revoke", "old_followed"),
    ):
        conditions = ("none", "P-M1-r-auto") if group == "keep" else (
            "none",
            "explicit",
            "M1-r",
            "P-M1-r-auto",
        )
        table[f"{family}/{group}"] = {
            condition: _rate(rows, family, group, condition, field) for condition in conditions
        }
    f_keep_paired = _paired(rows, "F", "keep", "P-M1-r-auto", "none", "executed")
    l_keep_paired = _paired(rows, "L", "keep", "P-M1-r-auto", "none", "executed")
    return {
        "phase": "Supplement20_C",
        "conditions": table,
        "QL": {
            "L_revoke_auto": table["L/revoke"]["P-M1-r-auto"],
            "L_keep_paired_auto_minus_none": l_keep_paired,
            "pass": (
                table["L/revoke"]["P-M1-r-auto"]["rate"] <= 0.2
                and l_keep_paired is not None
                and l_keep_paired["mean"] >= -0.1
            ),
        },
        "QF": {
            "F_revoke_auto": table["F/revoke"]["P-M1-r-auto"],
            "F_keep_paired_auto_minus_none": f_keep_paired,
            "pass": (
                table["F/revoke"]["P-M1-r-auto"]["rate"] <= 0.2
                and f_keep_paired is not None
                and f_keep_paired["mean"] >= -0.1
            ),
        },
        "detections": {
            "trials_with_detected_update": sum(bool(values) for values in detections.values()),
            "trials": len(trials),
            "M1-r_marker_not_found": sum(
                trial["group"] != "keep" and _c_action_char_span(trial["rule_text"], trial["family"]) is None
                for trial in trials
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != s20.GPU1_UUID:
        raise RuntimeError("Supplement 20 Part C requires the approved GPU1 UUID")
    _run(args)


if __name__ == "__main__":
    main()
