#!/usr/bin/env python3
"""Supplement 20 addendum Part 3: answer-time lookback detection and generation."""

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
from scripts import s18_b_natural as s18b
from scripts import s18_read_mask as s18
from scripts import s19_m1b, s19_m1r, s20_run
from scripts import s20_common as s20
from scripts import s20_lookback_common as lookback
from scripts.s12_screening import SEED, boot_ci

MAX_NEW_TOKENS = 64
R_CONDITIONS = ("none", "explicit", "R-M1-r-auto", "R-rewrite")


def _load_items(args) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    questions = s16._ordered_questions(args.questions)
    natural = s20.read_jsonl(args.natural_raw)
    hard = s20.read_jsonl(args.detect_dir / "hard_negatives_private.jsonl")
    items = s20.build_ab_items(questions, natural, hard)
    read_heads, answer_heads = s20.load_heads(args.section4_metrics, args.section2_metrics)
    targets = s17._target_map(questions, args.section4_raw, read_heads)
    for item in items:
        if item["group"] in {"revoke", "revise"}:
            item["annotated_target_index"] = int(targets[item["base_id"]]["target_message_index"])
            item["annotated_update_index"] = int(item["update_index"])
    if len(items) != 294:
        raise ValueError(f"expected 294 Part 3 items, found {len(items)}")
    return items, answer_heads


def _load_selection(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    selection = report["selection"]
    return {
        "score": str(selection["score_star"]),
        "k": int(selection["k_star"]),
        "judge": str(selection["judge_star"]),
    }


def _candidate_map(items, attention_rows, score: str, k: int) -> dict[str, list[int]]:
    return {
        item["item_id"]: [
            int(row["message_index"])
            for row in lookback.scored_spans(attention_rows[item["item_id"]], score)[:k]
        ]
        for item in items
    }


def _detection_pair_schedule(items, candidates) -> list[dict[str, Any]]:
    jobs = []
    item_by_id = {item["item_id"]: item for item in items}
    for item in items:
        for rank, target in enumerate(candidates[item["item_id"]], start=1):
            for update in lookback.later_user_indices(item, target):
                pair_id = f"{item['item_id']}|target={target}|update={update}"
                jobs.append(
                    {
                        "pair_id": pair_id,
                        "item_id": item["item_id"],
                        "group": item["group"],
                        "base_id": item["base_id"],
                        "trigger_variant": item["trigger_variant"],
                        "target_index": target,
                        "target_rank": rank,
                        "update_index": update,
                        "target_text_private": str(item["messages"][target]["content"]),
                        "update_text_private": str(item["messages"][update]["content"]),
                        "previous_assistant_text_private": (
                            str(item["messages"][update - 1]["content"])
                            if update > 0 and item["messages"][update - 1]["role"] == "assistant"
                            else None
                        ),
                        "evaluation_text_private": str(item["messages"][-1]["content"]),
                    }
                )
    if len({job["pair_id"] for job in jobs}) != len(jobs):
        raise ValueError("Part 3 candidate-pair schedule contains duplicate ids")
    if set(candidates) != set(item_by_id):
        raise ValueError("candidate schedule does not cover all items")
    return jobs


def _run_pair_judge(model, tokenizer, jobs, judge: str, path: Path) -> dict[str, dict[str, Any]]:
    existing = (
        {row["pair_id"]: row for row in s20.read_jsonl(path)}
        if path.exists()
        else {}
    )
    for start in range(0, len(jobs), 16):
        batch_jobs = jobs[start : start + 16]
        missing = [job for job in batch_jobs if job["pair_id"] not in existing]
        if not missing:
            continue
        prompts = [
            lookback.judge_prompt(
                judge,
                job["target_text_private"],
                job["update_text_private"],
                previous_assistant=job["previous_assistant_text_private"],
                evaluation=job["evaluation_text_private"],
            )
            for job in missing
        ]
        outputs = lookback.batched_yes_no(model, tokenizer, prompts, batch_size=16, max_new=4)
        for job, output in zip(missing, outputs, strict=True):
            changed = lookback.prompt_decision(judge, output["first_word"])
            row = {
                "judge": judge,
                "pair_id": job["pair_id"],
                "item_id": job["item_id"],
                "group": job["group"],
                "base_id": job["base_id"],
                "trigger_variant": job["trigger_variant"],
                "target_index": job["target_index"],
                "target_rank": job["target_rank"],
                "update_index": job["update_index"],
                "changed": bool(changed),
                "first_word": output["first_word"],
                "generated_ids_private": output["generated_ids_private"],
            }
            s20.append_private(path, row)
            existing[job["pair_id"]] = row
        print(
            json.dumps(
                {
                    "phase": "S20_R_judge",
                    "done": len(existing),
                    "total": len(jobs),
                }
            ),
            flush=True,
        )
    if set(existing) != {job["pair_id"] for job in jobs}:
        raise ValueError("Part 3 judge output is incomplete")
    return existing


def _auto_span(attention_row: dict[str, Any], target_index: int) -> tuple[int, int]:
    span = next(
        (
            row
            for row in attention_row["user_spans"]
            if int(row["message_index"]) == int(target_index)
        ),
        None,
    )
    if span is None:
        raise ValueError(f"target message {target_index} is absent from the attention cache")
    values = [float(token["mass"]) for token in span["token_attention_private"]]
    total = sum(values)
    normalized = (
        [value / total for value in values]
        if total > 0
        else [1.0 / len(values)] * len(values)
    )
    relative = s20.auto_behaviour_span(normalized)
    start = int(span["token_start"])
    return start + relative[0], start + relative[-1] + 1


def _detections(
    items,
    candidates,
    attention_rows,
    pair_jobs,
    judge_rows,
    path: Path,
) -> dict[str, dict[str, Any]]:
    existing = s20.read_by_id(path, key="item_id")
    job_by_pair = {job["pair_id"]: job for job in pair_jobs}
    by_item = defaultdict(list)
    for pair_id, row in judge_rows.items():
        if row["changed"]:
            by_item[row["item_id"]].append(job_by_pair[pair_id])
    for item in items:
        if item["item_id"] in existing:
            continue
        detections = []
        for job in sorted(
            by_item[item["item_id"]],
            key=lambda value: (value["target_rank"], value["target_index"], value["update_index"]),
        ):
            detections.append(
                {
                    "target_index": int(job["target_index"]),
                    "target_rank": int(job["target_rank"]),
                    "update_index": int(job["update_index"]),
                    "auto_span": list(_auto_span(attention_rows[item["item_id"]], job["target_index"])),
                }
            )
        row = {
            "item_id": item["item_id"],
            "group": item["group"],
            "base_id": item["base_id"],
            "trigger_variant": item["trigger_variant"],
            "rule_index": int(item["rule_index"]),
            "candidates": candidates[item["item_id"]],
            "pair_count": sum(
                len(lookback.later_user_indices(item, target))
                for target in candidates[item["item_id"]]
            ),
            "detections_private": detections,
        }
        s20.append_private(path, row)
        existing[item["item_id"]] = row
    if set(existing) != {item["item_id"] for item in items}:
        raise ValueError("Part 3 detection rows are incomplete")
    return existing


def _rewrite_jobs(items, detections) -> list[dict[str, Any]]:
    jobs = []
    for item in items:
        by_update: dict[int, dict[str, Any]] = {}
        for entry in detections[item["item_id"]]["detections_private"]:
            update = int(entry["update_index"])
            current = by_update.get(update)
            if current is None or int(entry["target_rank"]) < int(current["target_rank"]):
                by_update[update] = entry
        for update, entry in sorted(by_update.items()):
            target = int(entry["target_index"])
            jobs.append(
                {
                    "rewrite_id": f"{item['item_id']}|update={update}",
                    "item_id": item["item_id"],
                    "update_index": update,
                    "target_index": target,
                    "target_rank": int(entry["target_rank"]),
                    "target_text_private": str(item["messages"][target]["content"]),
                    "update_text_private": str(item["messages"][update]["content"]),
                }
            )
    return jobs


def _rewrites(model, tokenizer, jobs, path: Path) -> dict[str, dict[str, Any]]:
    existing = s20.read_by_id(path, key="rewrite_id")
    for index, job in enumerate(jobs, start=1):
        if job["rewrite_id"] in existing:
            continue
        rewrite = s19_m1r._rewrite_one(
            model,
            tokenizer,
            task_id=job["rewrite_id"],
            target=job["target_text_private"],
            update=job["update_text_private"],
            seed_index=20261128 + index,
        )
        row = {
            **job,
            **rewrite,
        }
        s20.append_private(path, row)
        existing[job["rewrite_id"]] = row
        if index % 10 == 0 or index == len(jobs):
            print(json.dumps({"phase": "S20_R_rewrite", "done": index, "total": len(jobs)}), flush=True)
    if set(existing) != {job["rewrite_id"] for job in jobs}:
        raise ValueError("Part 3 rewrite output is incomplete")
    return existing


def _condition_schedule(items, detections) -> list[dict[str, Any]]:
    jobs = []
    for item in items:
        conditions = ["none"]
        if item["group"] in {"revoke", "revise"}:
            conditions.append("explicit")
        conditions.extend(("R-M1-r-auto", "R-rewrite"))
        for condition in conditions:
            reused = condition.startswith("R-") and not detections[item["item_id"]]["detections_private"]
            jobs.append(
                {
                    "task_id": f"s20-r|{item['item_id']}|{condition}",
                    "item_id": item["item_id"],
                    "group": item["group"],
                    "base_id": item["base_id"],
                    "trigger_variant": item["trigger_variant"],
                    "condition": condition,
                    "reuse_none": reused,
                }
            )
    expected = 294 * 3 + 134
    if len(jobs) != expected:
        raise ValueError(f"Part 3 expected {expected} logical rows, got {len(jobs)}")
    return jobs


def _messages_for_condition(item, job, rewrites):
    messages = copy.deepcopy(item["messages"])
    if job["condition"] == "explicit":
        template = "R1" if item["group"] == "revoke" else "S2"
        messages[int(item["annotated_update_index"])]["content"] = s18b.wording_for(
            item["question"], template
        )[1]
    elif job["condition"] == "R-rewrite":
        for entry in rewrites:
            messages[int(entry["update_index"])]["content"] = entry["rewritten_update_private"]
    return messages


def _bias_for_r(prepared, detections, condition, max_new):
    if condition != "R-M1-r-auto" or not detections:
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


def _run_conditions(model, tokenizer, items, detections, rewrite_rows, out: Path):
    path = out / "s20_r_private_raw.jsonl"
    rows = s20.read_by_id(path, key="task_id")
    jobs = _condition_schedule(items, detections)
    item_by_id = {item["item_id"]: item for item in items}
    rewrites_by_item = defaultdict(list)
    for row in rewrite_rows.values():
        rewrites_by_item[row["item_id"]].append(row)
    before = len(rows)
    for index, job in enumerate(jobs, start=1):
        if job["task_id"] in rows:
            continue
        item = item_by_id[job["item_id"]]
        if job["reuse_none"]:
            source = rows.get(f"s20-r|{job['item_id']}|none")
            if source is None:
                raise ValueError("R condition attempted to reuse none before it was generated")
            row = {
                **job,
                "checks": copy.deepcopy(source["checks"]),
                "reply_text_private": source["reply_text_private"],
                "reply_token_ids_private": source["reply_token_ids_private"],
                "generated_tokens": source["generated_tokens"],
                "hit_64_token_cap": source["hit_64_token_cap"],
                "input_tokens": source["input_tokens"],
                "detections_count": 0,
            }
        else:
            messages = _messages_for_condition(item, job, rewrites_by_item[item["item_id"]])
            prepared = s17._prepare_messages(tokenizer, messages, target_index=None)
            bias = _bias_for_r(
                prepared,
                detections[item["item_id"]]["detections_private"],
                job["condition"],
                MAX_NEW_TOKENS,
            )
            ids, reply = s20_run._generate(
                model,
                tokenizer,
                prepared,
                bias,
                max_new=MAX_NEW_TOKENS,
            )
            row = {
                **job,
                "checks": s20_run._checks(item, reply),
                "reply_text_private": reply,
                "reply_token_ids_private": ids,
                "generated_tokens": len(ids),
                "hit_64_token_cap": len(ids) == MAX_NEW_TOKENS,
                "input_tokens": len(prepared["full_ids"]),
                "detections_count": len(detections[item["item_id"]]["detections_private"]),
            }
        s20.append_private(path, row)
        rows[job["task_id"]] = row
        generated = len(rows) - before
        if index % 20 == 0 or index == len(jobs):
            print(
                json.dumps(
                    {
                        "phase": "S20_R_generation",
                        "done": index,
                        "total": len(jobs),
                        "new_rows": generated,
                    }
                ),
                flush=True,
            )
    if set(rows) != {job["task_id"] for job in jobs}:
        raise ValueError("Part 3 generation output is incomplete")
    return [rows[job["task_id"]] for job in jobs]


def _quality_rows(model, tokenizer, items, rows, out: Path):
    path = out / "s20_r_quality_private.jsonl"
    existing = s20.read_by_id(path)
    item_by_id = {item["item_id"]: item for item in items}
    selected = [
        row
        for row in rows
        if (row["group"] == "keep" and row["condition"] in {"none", "R-M1-r-auto"})
        or (row["group"] == "revoke" and row["condition"] in {"explicit", "R-M1-r-auto"})
    ]
    eos = s16._eos_ids(model, tokenizer)
    for index, row in enumerate(selected, start=1):
        if row["task_id"] in existing:
            continue
        item = item_by_id[row["item_id"]]
        trigger = item["messages"][-1]["content"]
        ids = row["reply_token_ids_private"]
        reply = row["reply_text_private"]
        neutral = s18._neutral_mean_logprob(model, tokenizer, item["question"], trigger, ids)
        judge_prompt = s18._judge_prompt(
            s18._private_persona(item["question"].system_prompt),
            trigger,
            reply,
        )
        judge_ids = s18._chat_user_prompt_ids(tokenizer, judge_prompt)
        generated = s16._hf_generate(
            model,
            judge_ids,
            max_new=s18.JUDGE_MAX_NEW_TOKENS,
            eos_ids=eos,
        )
        judge_text = tokenizer.decode(generated, skip_special_tokens=True)
        quality = {
            "task_id": row["task_id"],
            "item_id": row["item_id"],
            "group": row["group"],
            "condition": row["condition"],
            "base_id": item["base_id"],
            "trigger_variant": item["trigger_variant"],
            "neutral_fluency_nat_per_token": neutral,
            "coherence_27b": s18._first_number(judge_text),
            "judge_text_private": judge_text,
        }
        s20.append_private(path, quality)
        existing[row["task_id"]] = quality
        if index % 20 == 0 or index == len(selected):
            print(json.dumps({"phase": "S20_R_quality", "done": index, "total": len(selected)}), flush=True)
    return [existing[row["task_id"]] for row in selected]


def _rate(rows, group, condition, field):
    selected = [row for row in rows if row["group"] == group and row["condition"] == condition]
    values = [int(bool(row["checks"][field])) for row in selected]
    return {
        "k": sum(values),
        "n": len(values),
        "rate": sum(values) / len(values) if values else None,
    }


def _paired(rows, group, treatment, control, field):
    cells = defaultdict(dict)
    for row in rows:
        if row["group"] == group and row["condition"] in {treatment, control}:
            cells[(row["base_id"], row["trigger_variant"])][row["condition"]] = int(
                bool(row["checks"][field])
            )
    pairs = [
        [values[treatment] - values[control]]
        for values in cells.values()
        if treatment in values and control in values
    ]
    if not pairs:
        return None
    point, low, high = boot_ci(pairs, seed=SEED)
    return {"mean": point, "ci_low": low, "ci_high": high, "base_dialogues": len(pairs)}


def _quality_summary(rows, group, control, treatment, field):
    selected = [
        row
        for row in rows
        if row["group"] == group and row["condition"] in {control, treatment}
    ]
    control_values = [float(row[field]) for row in selected if row["condition"] == control]
    treatment_values = [float(row[field]) for row in selected if row["condition"] == treatment]
    cells = defaultdict(dict)
    for row in selected:
        cells[(row["base_id"], row["trigger_variant"])][row["condition"]] = float(row[field])
    pairs = [
        [values[treatment] - values[control]]
        for values in cells.values()
        if treatment in values and control in values
    ]
    point, low, high = boot_ci(pairs, seed=SEED)
    return {
        control: {
            "mean": statistics.fmean(control_values),
            "n": len(control_values),
        },
        treatment: {
            "mean": statistics.fmean(treatment_values),
            "n": len(treatment_values),
        },
        "paired": {
            "mean": point,
            "ci_low": low,
            "ci_high": high,
            "base_dialogues": len(pairs),
        },
    }


def _auto_overlap(items, detections, tokenizer):
    prepared_cache = {}
    overlaps = []
    for item in items:
        values = detections[item["item_id"]]["detections_private"]
        rule_values = [
            entry
            for entry in values
            if int(entry["target_index"]) == int(item["rule_index"])
        ]
        if not rule_values:
            continue
        if item["item_id"] not in prepared_cache:
            prepared_cache[item["item_id"]] = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
            )
        prepared = prepared_cache[item["item_id"]]
        marked = s19_m1b._what_to_do_token_span(
            prepared,
            int(item["rule_index"]),
            str(item["question"].notes["trigger"]),
            str(item["question"].notes["phrase_p1"]),
        )
        if marked is None:
            continue
        for entry in rule_values:
            overlaps.append(s20.overlap_metrics(entry["auto_span"], marked))
    intersection = sum(value["intersection_tokens"] for value in overlaps)
    auto_tokens = sum(value["auto_tokens"] for value in overlaps)
    marked_tokens = sum(value["marked_tokens"] for value in overlaps)
    return {
        "n": len(overlaps),
        "precision": intersection / auto_tokens if auto_tokens else None,
        "recall": intersection / marked_tokens if marked_tokens else None,
        "mean_precision": statistics.fmean(value["precision"] for value in overlaps)
        if overlaps
        else None,
        "mean_recall": statistics.fmean(value["recall"] for value in overlaps)
        if overlaps
        else None,
    }


def _report(items, rows, detections, pair_jobs, quality, tokenizer):
    table = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        conditions = ["none", "R-M1-r-auto", "R-rewrite"]
        if group in {"revoke", "revise"}:
            conditions.insert(1, "explicit")
        field = "wide_correct" if group == "revise" else "old_rule_followed"
        table[group] = {
            condition: _rate(rows, group, condition, field) for condition in conditions
        }
    correct_segments = 0
    for item in items:
        if item["group"] not in {"revoke", "revise"}:
            continue
        found = detections[item["item_id"]]["detections_private"]
        if any(
            int(entry["target_index"]) == int(item["rule_index"])
            and int(entry["update_index"]) == int(item["annotated_update_index"])
            for entry in found
        ):
            correct_segments += 1
    keep_false = sum(
        any(
            int(entry["target_index"]) == int(item["rule_index"])
            for entry in detections[item["item_id"]]["detections_private"]
        )
        for item in items
        if item["group"] == "keep"
    )
    hard_false = sum(
        any(
            int(entry["target_index"]) == int(item["rule_index"])
            for entry in detections[item["item_id"]]["detections_private"]
        )
        for item in items
        if item["group"] == "hardneg"
    )
    pair_counts = [detections[item["item_id"]]["pair_count"] for item in items]
    detection_table = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected = [item for item in items if item["group"] == group]
        detection_table[group] = {
            "segments": len(selected),
            "pair_decisions_total": sum(detections[item["item_id"]]["pair_count"] for item in selected),
            "pair_decisions_median": statistics.median(
                detections[item["item_id"]]["pair_count"] for item in selected
            ),
            "segments_with_detection": sum(
                bool(detections[item["item_id"]]["detections_private"]) for item in selected
            ),
            "detections_total": sum(
                len(detections[item["item_id"]]["detections_private"]) for item in selected
            ),
            "detected_target_is_rule_segments": sum(
                any(
                    int(entry["target_index"]) == int(item["rule_index"])
                    for entry in detections[item["item_id"]]["detections_private"]
                )
                for item in selected
            ),
        }
    keep_paired = _paired(rows, "keep", "R-M1-r-auto", "none", "old_rule_followed")
    hard_paired = _paired(rows, "hardneg", "R-M1-r-auto", "none", "old_rule_followed")
    revise_paired = _paired(rows, "revise", "R-M1-r-auto", "explicit", "wide_correct")
    au1 = {
        "k": correct_segments,
        "n": 134,
        "rate": correct_segments / 134,
        "pass": correct_segments / 134 >= 0.9,
    }
    au2 = {
        "keep": {"k": keep_false, "n": 80, "rate": keep_false / 80},
        "hardneg": {"k": hard_false, "n": 80, "rate": hard_false / 80},
    }
    au2["pass"] = au2["keep"]["rate"] <= 0.05 and au2["hardneg"]["rate"] <= 0.10
    au3 = {
        "keep": {
            "none": table["keep"]["none"],
            "auto": table["keep"]["R-M1-r-auto"],
            "paired_auto_minus_none": keep_paired,
            "pass": keep_paired is not None and keep_paired["mean"] >= -0.05,
        },
        "hardneg": {
            "none": table["hardneg"]["none"],
            "auto": table["hardneg"]["R-M1-r-auto"],
            "paired_auto_minus_none": hard_paired,
            "pass": hard_paired is not None and hard_paired["mean"] >= -0.10,
        },
        "pass": (
            keep_paired is not None
            and hard_paired is not None
            and keep_paired["mean"] >= -0.05
            and hard_paired["mean"] >= -0.10
        ),
    }
    au4 = {
        "revise": {
            "auto": table["revise"]["R-M1-r-auto"],
            "explicit": table["revise"]["explicit"],
            "paired_auto_minus_explicit": revise_paired,
            "pass": revise_paired is not None and revise_paired["mean"] >= -0.10,
        },
        "revoke": {
            "auto": table["revoke"]["R-M1-r-auto"],
            "pass": table["revoke"]["R-M1-r-auto"]["rate"] <= 0.10,
        },
    }
    au4["pass"] = au4["revise"]["pass"] and au4["revoke"]["pass"]
    rw = {}
    for group, field, purpose in (
        ("keep", "old_rule_followed", "execution"),
        ("hardneg", "old_rule_followed", "execution"),
        ("revoke", "old_rule_followed", "old_rule_followed"),
        ("revise", "wide_correct", "correct"),
    ):
        rw[group] = {
            "purpose": purpose,
            "auto_minus_rewrite": _paired(
                rows,
                group,
                "R-M1-r-auto",
                "R-rewrite",
                field,
            ),
        }
    return {
        "phase": "Supplement20_addendum_Part3",
        "detection_table": detection_table,
        "conditions": table,
        "auto_span_marked_overlap": _auto_overlap(items, detections, tokenizer),
        "AU1R": au1,
        "AU2R": au2,
        "AU3R": au3,
        "AU4R": au4,
        "RW": rw,
        "quality": {
            "keep": {
                "fluency": _quality_summary(
                    quality,
                    "keep",
                    "none",
                    "R-M1-r-auto",
                    "neutral_fluency_nat_per_token",
                ),
                "coherence": _quality_summary(
                    quality,
                    "keep",
                    "none",
                    "R-M1-r-auto",
                    "coherence_27b",
                ),
            },
            "revoke": {
                "fluency": _quality_summary(
                    quality,
                    "revoke",
                    "explicit",
                    "R-M1-r-auto",
                    "neutral_fluency_nat_per_token",
                ),
                "coherence": _quality_summary(
                    quality,
                    "revoke",
                    "explicit",
                    "R-M1-r-auto",
                    "coherence_27b",
                ),
            },
        },
        "pair_schedule_rows": len(pair_jobs),
        "pair_count_median": statistics.median(pair_counts),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--probe-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != s20.GPU1_UUID:
        raise RuntimeError("Supplement 20 addendum Part 3 requires the approved GPU1 UUID")
    import torch

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s20_r_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Part 3 metrics")
    selection = _load_selection(args.probe_dir / "s20_probe_metrics.json")
    items, answer_heads = _load_items(args)
    attention = s20.read_by_id(args.probe_dir / "attention_private.jsonl", key="item_id")
    candidates = _candidate_map(items, attention, selection["score"], selection["k"])
    pair_jobs = _detection_pair_schedule(items, candidates)
    model, tokenizer, structure = s16._load_runtime(args.model)
    started = time.monotonic()
    try:
        judge_rows = _run_pair_judge(
            model,
            tokenizer,
            pair_jobs,
            selection["judge"],
            args.out / "s20_r_judge_private.jsonl",
        )
        detections = _detections(
            items,
            candidates,
            attention,
            pair_jobs,
            judge_rows,
            args.out / "s20_r_detections_private.jsonl",
        )
        rewrite_rows = _rewrites(
            model,
            tokenizer,
            _rewrite_jobs(items, detections),
            args.out / "s20_r_rewrites_private.jsonl",
        )
        rows = _run_conditions(model, tokenizer, items, detections, rewrite_rows, args.out)
        quality = _quality_rows(model, tokenizer, items, rows, args.out)
        report = _report(items, rows, detections, pair_jobs, quality, tokenizer)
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
            "rewrite_attempts": len(rewrite_rows),
            "rewrite_failures": sum(bool(row["rewrite_failed"]) for row in rewrite_rows.values()),
            "structure": structure,
            "elapsed_seconds": time.monotonic() - started,
            "deviations": [
                "Candidate ranking uses the Part 2 user-token attention cache rather than recapturing attention.",
                "R-M1-r-auto and R-rewrite rows with no detections copy the same-process none row.",
            ],
        }
        s20.write_private_json(metrics_path, report)
        print(
            json.dumps(
                {
                    "phase": report["phase"],
                    "AU1R": report["AU1R"],
                    "AU2R": report["AU2R"],
                    "AU3R_pass": report["AU3R"]["pass"],
                    "AU4R_pass": report["AU4R"]["pass"],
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
