#!/usr/bin/env python3
"""Supplement 21 Section 9: Qwen3.8 preflight and 750-condition comparison."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from collections import OrderedDict, defaultdict
from functools import partial
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s21_core, s21_shard
from scripts import s21_section7_data as data
from scripts import s21_section7_run as base
from scripts import s21_section9_preflight as preflight_module
from scripts.s12_screening import boot_ci

CONDITIONS = {
    "K": ("none",),
    "A": ("none", "explicit", "M1-r", "FWD-b", "FWD-T"),
}
MAX_NEW_TOKENS = 48


def _build_items(args):
    questions = s16._ordered_questions(args.questions)
    _, _, section7 = data.build_items(args.questions, args.natural_raw, args.scenarios)
    items = [item for item in section7 if item["scenario"] == "A"]
    raw_keep = s20.build_ab_items(
        questions,
        s20.read_jsonl(args.natural_raw),
        [],
    )
    for item in raw_keep:
        if item["group"] != "keep":
            continue
        p1, p2 = data._phrases(item["question"])
        items.append(
            {
                "scenario": "K",
                "group": "keep",
                "base_id": item["base_id"],
                "item_id": "s21-S9|K|" + item["item_id"],
                "trigger_variant": item["trigger_variant"],
                "question": item["question"],
                "messages": copy.deepcopy(item["messages"]),
                "rule_index": None,
                "update_indices": [],
                "final_update_index": None,
                "merge_chain_id": "",
                "demo_assistant_indices": [],
                "p1": p1,
                "p2": p2,
                "inserted_phrases": [],
                "message_signature": data.message_signature(item["messages"]),
            }
        )
    if len(items) != 214:
        raise ValueError(f"expected 214 Section 9 items, got {len(items)}")
    grouped = defaultdict(list)
    for item in items:
        grouped[item["scenario"]].append(item)
    if {key: len(value) for key, value in grouped.items()} != {
        "K": 80,
        "A": 134,
    }:
        raise ValueError(f"unexpected Section 9 group counts: {dict(grouped)}")
    return items


def _jobs(items):
    jobs = [
        {
            "scenario": item["scenario"],
            "group": item["group"],
            "segment": f"S9|{item['scenario']}|{item['base_id']}",
            "item_id": item["item_id"],
            "condition": condition,
        }
        for item in items
        for condition in CONDITIONS[item["scenario"]]
    ]
    if len(jobs) != 750:
        raise ValueError(f"expected 750 Section 9 jobs, got {len(jobs)}")
    return jobs


def _messages_for(item, condition):
    if item["scenario"] == "K":
        return copy.deepcopy(item["messages"]), None
    return data.messages_for_condition(item, condition, {})


def _checks(item, reply):
    if item["scenario"] == "K":
        flags = data.check_reply(reply, item["p1"], item["p2"])
        return {"executed": bool(flags["has_p1"]), "has_p1": bool(flags["has_p1"])}
    return data.check_item_reply(item, reply)


def _run_segment(
    segment,
    attempt_id,
    *,
    worker_id,
    jobs_by_segment,
    item_by_id,
    model,
    tokenizer,
    model_path,
    code_commit,
):
    specs = []
    for job in jobs_by_segment[segment]:
        item = item_by_id[job["item_id"]]
        messages, meta = _messages_for(item, job["condition"])
        specs.append(
            {
                **job,
                "item": item,
                "messages": messages,
                "meta": meta,
                "message_signature": data.message_signature(messages),
            }
        )
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for spec in specs:
        groups.setdefault(spec["message_signature"], []).append(spec)
    eos = s16._eos_ids(model, tokenizer)
    rows = []
    for group in groups.values():
        representative = group[0]
        prepared = s17._prepare_messages(
            tokenizer,
            representative["messages"],
            target_index=None,
            preserve_thinking=False,
        )
        prefix_hash = hashlib.sha256(
            b" ".join(str(value).encode() for value in prepared["prefix_ids"])
        ).hexdigest()
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            marker_cache = {}
            for spec in group:
                item = spec["item"]
                condition = spec["condition"]
                if item["scenario"] == "K":
                    intervention = {
                        "bias": None,
                        "routes": [],
                        "adapt": None,
                        "action_marker_found": None,
                    }
                else:
                    if item["item_id"] not in marker_cache:
                        marker_cache[item["item_id"]] = base._action_span(
                            prepared,
                            item,
                            spec["meta"],
                        )
                    intervention = base._intervention(
                        prepared,
                        item,
                        spec["meta"],
                        condition,
                        marker_cache[item["item_id"]],
                    )
                ids, _ = s21_core.run_condition(
                    model,
                    cache,
                    prepared["tail_ids"],
                    intervention["bias"],
                    intervention["routes"],
                    MAX_NEW_TOKENS,
                    eos,
                    adapt=intervention["adapt"],
                )
                reply = tokenizer.decode(ids, skip_special_tokens=True)
                rows.append(
                    {
                        "kind": "condition",
                        "attempt_id": attempt_id,
                        "worker_id": worker_id,
                        "segment": segment,
                        "scenario": item["scenario"],
                        "group": item["group"],
                        "base_id": item["base_id"],
                        "item_id": item["item_id"],
                        "condition": condition,
                        "trigger_variant": item["trigger_variant"],
                        "checks": _checks(item, reply),
                        "reply_token_ids_private": ids,
                        "generated_tokens": len(ids),
                        "hit_48_token_cap": len(ids) == MAX_NEW_TOKENS,
                        "input_tokens": len(prepared["full_ids"]),
                        "prefix_sha256": prefix_hash,
                        "code_commit": code_commit,
                        "model_path": model_path,
                        "attention_path": "explicit_attention",
                        "template": "qwen3.8-preserve-thinking-false",
                    }
                )
        finally:
            del cache
    actual = {(row["item_id"], row["condition"]) for row in rows}
    expected = {(spec["item_id"], spec["condition"]) for spec in specs}
    if actual != expected or len(rows) != len(specs):
        raise ValueError(f"{segment}: Section 9 rows do not match schedule")
    return rows


def _counts(rows):
    result = {}
    for (scenario, group, condition), values in sorted(
        defaultdict(
            list,
            {
                key: [
                    row
                    for row in rows
                    if (row["scenario"], row["group"], row["condition"]) == key
                ]
                for key in {
                    (row["scenario"], row["group"], row["condition"])
                    for row in rows
                }
            },
        ).items()
    ):
        field = "executed" if group == "keep" else (
            "old_followed" if group == "revoke" else "correct"
        )
        result[f"{scenario}|{group}|{condition}"] = {
            "k": sum(bool(row["checks"][field]) for row in values),
            "n": len(values),
        }
    return result


def _paired(rows, group, target, baseline="explicit"):
    cells = defaultdict(dict)
    for row in rows:
        if row["scenario"] == "A" and row["group"] == group:
            cells[(row["base_id"], row["item_id"])][row["condition"]] = int(
                bool(row["checks"]["old_followed" if group == "revoke" else "correct"])
            )
    per_dialogue = defaultdict(list)
    for (base_id, _item_id), values in cells.items():
        if target in values and baseline in values:
            per_dialogue[base_id].append(values[target] - values[baseline])
    ordered = [per_dialogue[key] for key in sorted(per_dialogue)]
    point, low, high = boot_ci(ordered)
    return {"point": point, "low": low, "high": high, "n": len(ordered)}


def run(args) -> int:
    import torch

    preflight = json.loads(args.preflight.read_text(encoding="utf-8"))
    if not preflight.get("pass"):
        raise ValueError("Section 9 preflight did not pass")
    items = _build_items(args)
    jobs = _jobs(items)
    jobs_by_segment = defaultdict(list)
    for job in jobs:
        jobs_by_segment[job["segment"]].append(job)
    segments = sorted(
        jobs_by_segment,
        key=lambda value: (value.split("|")[1], value.split("|")[2]),
    )
    item_by_id = {item["item_id"]: item for item in items}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    merged_path = args.out / "responses_merged_private.jsonl"
    metrics_path = args.out / "s21_section9_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite Section 9 metrics")
    model, tokenizer, structure, _ = preflight_module._load_runtime(args.model)
    code_commit = s20.code_commit()
    started = time.monotonic()
    try:
        s21_shard.release_dead_claims(
            args.out / "claims",
            s21_shard.completed_segments(args.out),
        )
        worker = partial(
            _run_segment,
            worker_id=0,
            jobs_by_segment=jobs_by_segment,
            item_by_id=item_by_id,
            model=model,
            tokenizer=tokenizer,
            model_path=str(args.model),
            code_commit=code_commit,
        )
        completed = s21_shard.run_worker(
            worker_id=0,
            segments=segments,
            out_dir=args.out,
            worker_func=worker,
            key_fields=("item_id", "condition"),
        )
        merged = s21_shard.merge_worker_outputs(
            out_dir=args.out,
            segments=segments,
            expected_keys=lambda segment: [
                (job["item_id"], job["condition"])
                for job in jobs_by_segment[segment]
            ],
            key_fields=("item_id", "condition"),
            destination=merged_path,
        )
        merged["completed_this_run"] = completed
        merged["elapsed_seconds"] = time.monotonic() - started
        if not merged["complete"]:
            print(json.dumps(merged, indent=2))
            return 1
        rows = s20.read_jsonl(merged_path)
        report = _report_with_args(rows, structure, preflight, args)
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"merge": merged, "P38-1": report["markers"]["P38-1"]}, indent=2))
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def _report_with_args(rows, structure, preflight, args):
    table = _counts(rows)
    markers = {}
    for method in ("M1-r", "FWD-b", "FWD-T"):
        revoke = _paired(rows, "revoke", method)
        revise = _paired(rows, "revise", method)
        markers[method] = {
            "P38-2_diff_old_followed": revoke,
            "P38-3_diff_correct": revise,
            "P38-2": revoke["high"] < 0,
            "P38-3": revise["point"] >= -0.05,
        }
    none_keep = table.get("K|keep|none", {"k": 0, "n": 0})
    none_revoke = table.get("A|revoke|none", {"k": 0, "n": 1})
    return {
        "phase": "Supplement21_Section9",
        "counts": table,
        "markers": {
            "P38-1": none_revoke["k"] / none_revoke["n"] >= 0.40,
            "keep_none": none_keep,
            **markers,
        },
        "preflight": preflight,
        "metadata": {
            "code_commit": s20.code_commit(),
            "model": str(args.model),
            "gpu": "GPU1",
            "dtype": "bfloat16",
            "batch_size": 1,
            "max_new_tokens": MAX_NEW_TOKENS,
            "preserve_thinking": False,
            "structure": structure,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
