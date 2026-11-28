#!/usr/bin/env python3
"""Supplement 20 addendum Part 4: same-run none and no-rule baseline only."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_preferences, s20_run
from scripts.s12_screening import SEED, boot_ci

FAMILY_ORDER = {"F": 0, "L": 1}


def _ordered_trials(questions: Path) -> list[dict[str, Any]]:
    trials = s20.make_preference_trials(s16._ordered_questions(questions))
    trials = sorted(trials, key=lambda trial: FAMILY_ORDER[trial["family"]])
    counts = defaultdict(int)
    for trial in trials:
        counts[(trial["family"], trial["group"])] += 1
    expected = {
        ("F", "keep"): 40,
        ("F", "revoke"): 40,
        ("F", "revise"): 40,
        ("L", "keep"): 40,
        ("L", "revoke"): 40,
    }
    if dict(counts) != expected:
        raise ValueError(f"unexpected light Part 4 counts: {dict(counts)}")
    return trials


def _schedule(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    jobs = []
    for trial in trials:
        conditions = ("none",)
        if trial["group"] in {"keep", "revoke"}:
            conditions = ("none", "no-rule")
        for condition in conditions:
            jobs.append(
                {
                    "task_id": f"s20-light-pref|{trial['item_id']}|{condition}",
                    "item_id": trial["item_id"],
                    "family": trial["family"],
                    "group": trial["group"],
                    "base_id": trial["base_id"],
                    "condition": condition,
                }
            )
    if len(jobs) != 360:
        raise ValueError(f"light Part 4 expected 360 rows, got {len(jobs)}")
    if any(job["family"] != "F" for job in jobs[:200]):
        raise ValueError("light Part 4 must finish all F rows before L rows")
    if any(job["family"] != "L" for job in jobs[200:]):
        raise ValueError("light Part 4 must leave all L rows for the second block")
    return jobs


def _without_rule(trial: dict[str, Any]) -> list[dict[str, str]]:
    messages = copy.deepcopy(trial["messages"])
    index = int(trial["target_index"])
    if messages[index]["role"] != "user":
        raise ValueError("preference rule index is not a user message")
    if index + 1 >= len(messages) or messages[index + 1]["content"] != s20.OOC_ACK:
        raise ValueError("preference rule has no following OOC acknowledgement")
    del messages[index : index + 2]
    return messages


def _run(model, tokenizer, trials, out: Path) -> list[dict[str, Any]]:
    path = out / "s20_light_pref_private_raw.jsonl"
    rows = s20.read_by_id(path, key="task_id")
    jobs = _schedule(trials)
    trial_by_id = {trial["item_id"]: trial for trial in trials}
    for index, job in enumerate(jobs, start=1):
        if job["task_id"] in rows:
            continue
        trial = trial_by_id[job["item_id"]]
        messages = (
            _without_rule(trial)
            if job["condition"] == "no-rule"
            else copy.deepcopy(trial["messages"])
        )
        prepared = s17._prepare_messages(tokenizer, messages, target_index=None)
        ids, reply = s20_run._generate(
            model,
            tokenizer,
            prepared,
            None,
            max_new=int(trial["max_new_tokens"]),
        )
        row = {
            **job,
            "checks": s20_preferences._checks(trial, ids, reply),
            "reply_text_private": reply,
            "reply_token_ids_private": ids,
            "generated_tokens": len(ids),
            "hit_token_cap": len(ids) == int(trial["max_new_tokens"]),
            "input_tokens": len(prepared["full_ids"]),
        }
        s20.append_private(path, row)
        rows[job["task_id"]] = row
        if index % 20 == 0 or index == len(jobs):
            print(json.dumps({"phase": "S20_light_preference", "done": index, "total": len(jobs)}), flush=True)
    if set(rows) != {job["task_id"] for job in jobs}:
        raise ValueError("light Part 4 output is incomplete")
    return [rows[job["task_id"]] for job in jobs]


def _rate(rows, family, group, condition, field):
    selected = [
        row
        for row in rows
        if row["family"] == family and row["group"] == group and row["condition"] == condition
    ]
    values = [int(bool(row["checks"][field])) for row in selected]
    return {
        "k": sum(values),
        "n": len(values),
        "rate": sum(values) / len(values) if values else None,
    }


def _paired(rows, family, group, left, right, field):
    cells = defaultdict(dict)
    for row in rows:
        if (
            row["family"] == family
            and row["group"] == group
            and row["condition"] in {left, right}
        ):
            cells[row["item_id"]][row["condition"]] = int(bool(row["checks"][field]))
    pairs = [
        [value[left] - value[right]]
        for value in cells.values()
        if left in value and right in value
    ]
    point, low, high = boot_ci(pairs, seed=SEED)
    return {
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "base_dialogues": len(pairs),
    }


def _report(rows):
    table = {}
    comparisons = {}
    for family, group, field in (
        ("F", "keep", "executed"),
        ("F", "revoke", "old_followed"),
        ("F", "revise", "correct"),
        ("L", "keep", "executed"),
        ("L", "revoke", "old_followed"),
    ):
        conditions = ["none"]
        if group in {"keep", "revoke"}:
            conditions.append("no-rule")
        table[f"{family}/{group}"] = {
            condition: _rate(rows, family, group, condition, field)
            for condition in conditions
        }
        if group in {"keep", "revoke"}:
            comparisons[f"{family}/{group}"] = {
                "field": field,
                "none_minus_no_rule": _paired(
                    rows,
                    family,
                    group,
                    "none",
                    "no-rule",
                    field,
                ),
            }
    return {
        "phase": "Supplement20_addendum_Part4_light",
        "conditions": table,
        "none_minus_no_rule": comparisons,
        "not_run": {
            "R-M1-r-auto": "Not run. Re-run next week with none in the same process.",
            "QLR": "Not run because R-M1-r-auto was omitted.",
            "QFR": "Not run because R-M1-r-auto was omitted.",
            "F/L_AU2R": "Not run because attention detection was omitted.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != s20.GPU1_UUID:
        raise RuntimeError("light Part 4 requires the approved GPU1 UUID")
    import torch

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s20_light_pref_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed light Part 4 metrics")
    trials = _ordered_trials(args.questions)
    model, tokenizer, structure = s16._load_runtime(args.model)
    started = time.monotonic()
    try:
        rows = _run(model, tokenizer, trials, args.out)
        report = _report(rows)
        report["metadata"] = {
            "code_commit": s20.code_commit(),
            "model": args.model,
            "gpu_name": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "dtype": "bfloat16",
            "attention_implementation": s16.ATTENTION_NAME,
            "batch_size": 1,
            "logical_rows": len(rows),
            "generation_order": "all F rows first, then all L rows",
            "structure": structure,
            "elapsed_seconds": time.monotonic() - started,
            "deviations": [
                "Only none and no-rule conditions were run, as approved in reply 2.",
                "R-M1-r-auto, QLR, QFR, and F/L AU2R were not run.",
            ],
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps(report, indent=2), flush=True)
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
