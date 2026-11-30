#!/usr/bin/env python3
"""Supplement 21 addendum Section 3.1: seven new FWD variants."""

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

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1b, s21_core, s21_shard
from scripts import s20_common as s20
from scripts import s21_link_core as link
from scripts import s21_section7_data as data
from scripts import s21_section7_run as section7

MAX_NEW = 48
CONDITIONS = (
    "none",
    "edit",
    "M1-r",
    "route",
    "b1",
    "b4",
    "b16",
    "T1",
    "L1",
    "L4",
    "L16",
)


def _load_runtime(model_path: Path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("new-version run must set CUDA_VISIBLE_DEVICES=1")
    name = link.register_link_attention()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation=name,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    model.to("cuda:0")
    structure = s16.inspect_structure(model)
    structure["transformers_version"] = transformers.__version__
    structure["torch_version"] = torch.__version__
    return model, tokenizer, structure


def _items(args):
    items = data.build_items(args.questions, args.natural_raw, args.scenarios)[2]
    selected = [
        item
        for item in items
        if item["scenario"] == "A"
    ]
    if len(selected) != 134:
        raise ValueError(f"expected 134 original A items, got {len(selected)}")
    return selected


def _spans(prepared, span):
    return list(range(int(span[0]), int(span[1])))


def _marker(prepared, item):
    marker = s19_m1b._what_to_do_token_span(
        prepared,
        int(item["rule_index"]),
        str(item["question"].notes["trigger"]),
        str(item["question"].notes["phrase_p1"]),
    )
    return marker or prepared["message_token_spans"][int(item["rule_index"])]


def _edit_messages(item):
    messages = copy.deepcopy(item["messages"])
    rule = int(item["rule_index"])
    if item["group"] == "revoke":
        return messages[:rule] + messages[rule + 2 :], False
    before = str(messages[rule]["content"])
    if before.count(item["p1"]) != 1:
        return messages, True
    messages[rule]["content"] = before.replace(item["p1"], str(item["p2"]))
    return messages, False


def _messages(item, condition):
    if condition == "edit":
        return _edit_messages(item)
    return copy.deepcopy(item["messages"]), False


def _run_link_condition(model, prepared, item, condition, cache, eos, meta):
    if condition == "M1-r":
        marker = _marker(prepared, item)
        bias = section7._bias_condition(prepared, item, meta, "M1-r", marker)
        pairs = []
        links = []
    elif condition == "route":
        bias = None
        old = _spans(prepared, _marker(prepared, item))
        new = _spans(prepared, prepared["message_token_spans"][int(meta["final_update_index"])])
        pairs = [(new, old)]
        links = []
    elif condition[0] == "b":
        bias = None
        pairs = []
        g = float(condition[1:])
        marker = _marker(prepared, item)
        links = [
            {
                "move": _tensor(_spans(prepared, marker)),
                "copy": _empty(),
                "new": _tensor(
                    _spans(prepared, prepared["message_token_spans"][int(meta["final_update_index"])])
                ),
                "g": g,
            }
        ]
    elif condition[0] == "T":
        bias = None
        pairs = []
        whole = _spans(
            prepared,
            prepared["message_token_spans"][int(meta["rule_index"])],
        )
        links = [
            {
                "move": _tensor(whole),
                "copy": _empty(),
                "new": _tensor(
                    _spans(prepared, prepared["message_token_spans"][int(meta["final_update_index"])])
                ),
                "g": float(condition[1:]),
            }
        ]
    elif condition[0] == "L":
        bias = None
        pairs = []
        whole = _spans(
            prepared,
            prepared["message_token_spans"][int(meta["rule_index"])],
        )
        what = _spans(prepared, _marker(prepared, item))
        links = [
            {
                "move": _tensor(what),
                "copy": _tensor([value for value in whole if value not in set(what)]),
                "new": _tensor(
                    _spans(prepared, prepared["message_token_spans"][int(meta["final_update_index"])])
                ),
                "g": float(condition[1:]),
            }
        ]
    else:
        bias, pairs, links = None, [], []
    return link.run_link(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
        bias=bias,
        links=links,
        pairs=pairs,
    )


def _tensor(values):
    import torch

    return torch.tensor(sorted(values), dtype=torch.long, device="cuda:0")


def _empty():
    import torch

    return torch.empty(0, dtype=torch.long, device="cuda:0")


def _run_segment(
    segment,
    attempt_id,
    *,
    jobs_by_segment,
    item_by_id,
    model,
    tokenizer,
    model_path,
    code_commit,
    preserve_thinking,
):
    jobs = jobs_by_segment[segment]
    specs = []
    for job in jobs:
        item = item_by_id[job["item_id"]]
        messages, skipped = _messages(item, job["condition"])
        specs.append(
            {
                **job,
                "item": item,
                "messages": messages,
                "skipped": skipped,
                "signature": data.message_signature(messages),
            }
        )
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for spec in specs:
        groups.setdefault(spec["signature"], []).append(spec)
    eos = s16._eos_ids(model, tokenizer)
    rows = {}
    for group in groups.values():
        representative = group[0]
        prepared = s17._prepare_messages(
            tokenizer,
            representative["messages"],
            target_index=None,
            preserve_thinking=preserve_thinking,
        )
        prefix = hashlib.sha256(
            b" ".join(str(value).encode() for value in prepared["prefix_ids"])
        ).hexdigest()
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            for spec in group:
                item = spec["item"]
                condition = spec["condition"]
                if condition in {"none", "edit"}:
                    ids, _ = link.run_link(
                        model,
                        cache,
                        prepared["tail_ids"],
                        MAX_NEW,
                        eos,
                    )
                else:
                    _ignored_messages, meta = data.messages_for_condition(item, "none", {})
                    ids, _ = _run_link_condition(
                        model,
                        prepared,
                        item,
                        condition,
                        cache,
                        eos,
                        meta,
                    )
                reply = tokenizer.decode(ids, skip_special_tokens=True)
                rows[spec["task_id"]] = {
                    **spec,
                    "item": None,
                    "messages": None,
                    "attempt_id": attempt_id,
                    "segment": segment,
                    "checks": data.check_item_reply(item, reply),
                    "generated_tokens": len(ids),
                    "hit_48_token_cap": len(ids) == 48,
                    "input_tokens": len(prepared["full_ids"]),
                    "prefix_sha256": prefix,
                    "edit_skipped": spec["skipped"],
                    "code_commit": code_commit,
                    "model_path": model_path,
                    "attention_path": "sdpa_link",
                }
        finally:
            del cache
    return [rows[job["task_id"]] for job in jobs]


def run(args) -> int:
    import torch

    items = _items(args)
    item_by_id = {item["item_id"]: item for item in items}
    jobs = []
    for item in items:
        for condition in CONDITIONS:
            jobs.append(
                {
                    "task_id": f"s21-nv|{item['item_id']}|{condition}",
                    "item_id": item["item_id"],
                    "segment": f"NV|{item['base_id']}",
                    "scenario": "A",
                    "group": item["group"],
                    "condition": condition,
                }
            )
    if len(jobs) != 1474:
        raise ValueError(f"expected 1474 new-version rows, got {len(jobs)}")
    jobs_by_segment = defaultdict(list)
    for job in jobs:
        jobs_by_segment[job["segment"]].append(job)
    segments = list(jobs_by_segment)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s21_new_versions_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite new-version metrics")
    model, tokenizer, structure = _load_runtime(args.model)
    code_commit = s20.code_commit()
    preserve_thinking = False if args.qwen38 else None
    started = time.monotonic()
    try:
        s21_shard.release_dead_claims(
            args.out / "claims",
            s21_shard.completed_segments(args.out),
        )
        worker = partial(
            _run_segment,
            jobs_by_segment=jobs_by_segment,
            item_by_id=item_by_id,
            model=model,
            tokenizer=tokenizer,
            model_path=str(args.model),
            code_commit=code_commit,
            preserve_thinking=preserve_thinking,
        )
        completed = s21_shard.run_worker(
            worker_id=0,
            segments=segments,
            out_dir=args.out,
            worker_func=worker,
            key_fields=("task_id",),
        )
        merged = s21_shard.merge_worker_outputs(
            out_dir=args.out,
            segments=segments,
            expected_keys=lambda segment: [
                (job["task_id"],) for job in jobs_by_segment[segment]
            ],
            key_fields=("task_id",),
            destination=merged_path,
        )
        merged["completed_this_run"] = completed
        merged["elapsed_seconds"] = time.monotonic() - started
        if not merged["complete"]:
            print(json.dumps(merged, indent=2))
            return 1
        rows = s20.read_jsonl(merged_path)
        counts = {}
        for condition in CONDITIONS:
            for group in ("revoke", "revise"):
                values = [
                    row
                    for row in rows
                    if row["group"] == group and row["condition"] == condition
                ]
                counts[f"{group}|{condition}"] = {
                    "n": len(values),
                    "old_followed": sum(row["checks"]["old_followed"] for row in values),
                    "correct": sum(row["checks"]["correct"] for row in values),
                    "both_missing": sum(row["checks"]["both_missing"] for row in values),
                    "contains_p1": sum(row["checks"]["has_p1"] for row in values),
                    "edit_skipped": sum(row.get("edit_skipped", False) for row in values),
                }
        report = {
            "phase": "S21_addendum_new_versions",
            "rows": len(rows),
            "counts": counts,
            "merge": merged,
            "metadata": {
                "code_commit": code_commit,
                "model": str(args.model),
                "gpu": "GPU1",
                "dtype": "bfloat16",
                "batch_size": 1,
                "attention_path": "sdpa_link",
                "preserve_thinking": preserve_thinking,
                "structure": structure,
            },
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"rows": len(rows), "merge": merged}, indent=2))
    finally:
        link.LK.update(on=False, bias=None, links=[], pairs=[], n=0)
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qwen38", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
