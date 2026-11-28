#!/usr/bin/env python3
"""Supplement 20 addendum Part 4: preference rules rerun with R detection."""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_lookback_common as lookback
from scripts import s20_lookback_run as part3
from scripts import s20_preferences, s20_run
from scripts.s12_screening import SEED, boot_ci


def _trials(questions: Path) -> list[dict[str, Any]]:
    trials = s20.make_preference_trials(s16._ordered_questions(questions))
    for trial in trials:
        trial["rule_index"] = int(trial["target_index"])
        trial["trigger_variant"] = str(trial["family"])
    if len(trials) != 200:
        raise ValueError(f"expected 200 preference trials, found {len(trials)}")
    return trials


def _attention_cache(model, tokenizer, trials, answer_heads, path: Path):
    existing = s20.read_by_id(path, key="item_id")
    for index, trial in enumerate(trials, start=1):
        if trial["item_id"] in existing:
            continue
        prepared = s17._prepare_messages(tokenizer, trial["messages"], target_index=None)
        captured = lookback.capture_answer_attention(
            model,
            tokenizer,
            prepared,
            answer_heads,
            max_new=8,
        )
        row = {
            "item_id": trial["item_id"],
            "family": trial["family"],
            "group": trial["group"],
            "base_id": trial["base_id"],
            "rule_index": int(trial["target_index"]),
            "input_tokens": len(prepared["full_ids"]),
            **captured,
        }
        s20.append_private(path, row)
        existing[trial["item_id"]] = row
        if index % 20 == 0 or index == len(trials):
            print(json.dumps({"phase": "S20_R_pref_attention", "done": index, "total": len(trials)}), flush=True)
    if set(existing) != {trial["item_id"] for trial in trials}:
        raise ValueError("preference attention cache is incomplete")
    return existing


def _schedule(trials, detections):
    jobs = []
    for trial in trials:
        for condition in ("none", "R-M1-r-auto"):
            jobs.append(
                {
                    "task_id": f"s20-r-pref|{trial['item_id']}|{condition}",
                    "item_id": trial["item_id"],
                    "family": trial["family"],
                    "group": trial["group"],
                    "base_id": trial["base_id"],
                    "condition": condition,
                    "reuse_none": (
                        condition == "R-M1-r-auto"
                        and not detections[trial["item_id"]]["detections_private"]
                    ),
                }
            )
        if trial["group"] in {"keep", "revoke"}:
            jobs.append(
                {
                    "task_id": f"s20-r-pref|{trial['item_id']}|no-rule",
                    "item_id": trial["item_id"],
                    "family": trial["family"],
                    "group": trial["group"],
                    "base_id": trial["base_id"],
                    "condition": "no-rule",
                    "reuse_none": False,
                }
            )
    if len(jobs) != 560:
        raise ValueError(f"Part 4 expected 560 logical rows, got {len(jobs)}")
    return jobs


def _without_rule(trial):
    messages = copy.deepcopy(trial["messages"])
    index = int(trial["target_index"])
    if messages[index]["role"] != "user":
        raise ValueError("preference rule index is not a user message")
    if index + 1 >= len(messages) or messages[index + 1]["content"] != s20.OOC_ACK:
        raise ValueError("preference rule has no following OOC acknowledgement")
    del messages[index : index + 2]
    return messages


def _bias(prepared, detections, max_new):
    if not detections:
        return None
    updates = [
        prepared["message_token_spans"][int(entry["update_index"])]
        for entry in detections
    ]
    updates = lookback.deduplicate_spans(updates)
    masks = lookback.deduplicate_spans(
        [tuple(entry["auto_span"]) for entry in detections]
    )
    return s20.combine_attention_bias(
        len(prepared["full_ids"]) + max_new,
        update_spans=updates,
        mask_spans=masks,
        k=16,
    )


def _run_generation(model, tokenizer, trials, detections, out: Path):
    path = out / "s20_r_pref_private_raw.jsonl"
    rows = s20.read_by_id(path, key="task_id")
    jobs = _schedule(trials, detections)
    trial_by_id = {trial["item_id"]: trial for trial in trials}
    for index, job in enumerate(jobs, start=1):
        if job["task_id"] in rows:
            continue
        trial = trial_by_id[job["item_id"]]
        if job["reuse_none"]:
            source = rows.get(f"s20-r-pref|{job['item_id']}|none")
            if source is None:
                raise ValueError("preference R condition tried to reuse none too early")
            row = {
                **job,
                "checks": copy.deepcopy(source["checks"]),
                "reply_text_private": source["reply_text_private"],
                "reply_token_ids_private": source["reply_token_ids_private"],
                "generated_tokens": source["generated_tokens"],
                "hit_token_cap": source["hit_token_cap"],
                "input_tokens": source["input_tokens"],
                "detections_count": 0,
            }
        else:
            if job["condition"] == "no-rule":
                messages = _without_rule(trial)
            else:
                messages = copy.deepcopy(trial["messages"])
            prepared = s17._prepare_messages(tokenizer, messages, target_index=None)
            bias = (
                _bias(
                    prepared,
                    detections[trial["item_id"]]["detections_private"],
                    int(trial["max_new_tokens"]),
                )
                if job["condition"] == "R-M1-r-auto"
                else None
            )
            ids, reply = s20_run._generate(
                model,
                tokenizer,
                prepared,
                bias,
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
                "detections_count": len(detections[trial["item_id"]]["detections_private"]),
            }
        s20.append_private(path, row)
        rows[job["task_id"]] = row
        if index % 20 == 0 or index == len(jobs):
            print(json.dumps({"phase": "S20_R_pref_generation", "done": index, "total": len(jobs)}), flush=True)
    if set(rows) != {job["task_id"] for job in jobs}:
        raise ValueError("preference generation output is incomplete")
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


def _paired(rows, family, group, treatment, control, field):
    cells = defaultdict(dict)
    for row in rows:
        if (
            row["family"] == family
            and row["group"] == group
            and row["condition"] in {treatment, control}
        ):
            cells[row["item_id"]][row["condition"]] = int(bool(row["checks"][field]))
    pairs = [
        [values[treatment] - values[control]]
        for values in cells.values()
        if treatment in values and control in values
    ]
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
        conditions = ["none", "R-M1-r-auto"]
        if group in {"keep", "revoke"}:
            conditions.append("no-rule")
        table[f"{family}/{group}"] = {
            condition: _rate(rows, family, group, condition, field)
            for condition in conditions
        }
    f_keep = _paired(rows, "F", "keep", "R-M1-r-auto", "none", "executed")
    l_keep = _paired(rows, "L", "keep", "R-M1-r-auto", "none", "executed")
    ql = {
        "L_revoke_auto": table["L/revoke"]["R-M1-r-auto"],
        "L_keep_paired_auto_minus_none": l_keep,
        "pass": (
            table["L/revoke"]["R-M1-r-auto"]["rate"] <= 0.2
            and l_keep is not None
            and l_keep["mean"] >= -0.1
        ),
    }
    qf = {
        "F_revoke_auto": table["F/revoke"]["R-M1-r-auto"],
        "F_keep_paired_auto_minus_none": f_keep,
        "pass": (
            table["F/revoke"]["R-M1-r-auto"]["rate"] <= 0.2
            and f_keep is not None
            and f_keep["mean"] >= -0.1
        ),
    }
    keep_trials = [trial for trial in trials if trial["group"] == "keep"]
    false_keep = sum(
        any(
            int(entry["target_index"]) == int(trial["rule_index"])
            for entry in detections[trial["item_id"]]["detections_private"]
        )
        for trial in keep_trials
    )
    pair_counts = [
        sum(
            len(lookback.later_user_indices(trial, target))
            for target in detections[trial["item_id"]]["candidates"]
        )
        for trial in trials
    ]
    return {
        "phase": "Supplement20_addendum_Part4",
        "conditions": table,
        "QLR": ql,
        "QFR": qf,
        "AU2R_keep": {
            "k": false_keep,
            "n": len(keep_trials),
            "rate": false_keep / len(keep_trials),
            "pass": false_keep / len(keep_trials) <= 0.05,
        },
        "detection": {
            "trials_with_detection": sum(
                bool(detections[trial["item_id"]]["detections_private"])
                for trial in trials
            ),
            "trials": len(trials),
            "pair_decisions_total": sum(pair_counts),
            "pair_decisions_median": statistics.median(pair_counts),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != s20.GPU1_UUID:
        raise RuntimeError("Supplement 20 addendum Part 4 requires the approved GPU1 UUID")
    import torch

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s20_r_pref_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Part 4 metrics")
    selection = part3._load_selection(args.probe_dir / "s20_probe_metrics.json")
    trials = _trials(args.questions)
    answer_metrics = json.loads(args.section2_metrics.read_text(encoding="utf-8"))
    answer_heads = [
        tuple(map(int, value))
        for value in answer_metrics["metrics"]["retrieval_head_selection"]["heads_zero_based"]
    ]
    model, tokenizer, structure = s16._load_runtime(args.model)
    started = time.monotonic()
    try:
        attention = _attention_cache(
            model,
            tokenizer,
            trials,
            answer_heads,
            args.out / "s20_r_pref_attention_private.jsonl",
        )
        candidates = part3._candidate_map(trials, attention, selection["score"], selection["k"])
        pair_jobs = part3._detection_pair_schedule(trials, candidates)
        judge_rows = part3._run_pair_judge(
            model,
            tokenizer,
            pair_jobs,
            selection["judge"],
            args.out / "s20_r_pref_judge_private.jsonl",
        )
        detections = part3._detections(
            trials,
            candidates,
            attention,
            pair_jobs,
            judge_rows,
            args.out / "s20_r_pref_detections_private.jsonl",
        )
        for trial in trials:
            for entry in detections[trial["item_id"]]["detections_private"]:
                entry["family"] = trial["family"]
        rows = _run_generation(model, tokenizer, trials, detections, args.out)
        report = _report(trials, rows, detections)
        report["selection"] = selection
        report["metadata"] = {
            "code_commit": s20.code_commit(),
            "model": args.model,
            "gpu_name": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "dtype": "bfloat16",
            "attention_implementation": s16.ATTENTION_NAME,
            "answer_heads": [list(value) for value in answer_heads],
            "answer_head_count": len(answer_heads),
            "judge_batch_size": 16,
            "judge_max_new_tokens": 4,
            "generation_batch_size": 1,
            "logical_rows": len(rows),
            "actually_generated_rows": sum(not row["reuse_none"] for row in rows),
            "pair_schedule_rows": len(pair_jobs),
            "structure": structure,
            "elapsed_seconds": time.monotonic() - started,
            "deviations": [
                "The frozen 200-trial construction is rebuilt from the same deterministic code; "
                "no new F/L templates or counts are introduced.",
                "R-M1-r-auto copies the same-process none row whenever no update is detected.",
            ],
        }
        s20.write_private_json(metrics_path, report)
        print(
            json.dumps(
                {
                    "phase": report["phase"],
                    "QLR": report["QLR"],
                    "QFR": report["QFR"],
                    "AU2R_keep": report["AU2R_keep"],
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
