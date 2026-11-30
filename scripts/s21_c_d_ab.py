#!/usr/bin/env python3
"""Addendum Section 7: C/D A/B comparison."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1b, s21_core, s21_shard
from scripts import s20_common as s20
from scripts import s21_link_core as link
from scripts import s21_new_versions as new_versions
from scripts import s21_section7_data as data

MAX_NEW = 48
CONDITIONS = ("none", "M1-r", "A", "B")


def _items(args):
    all_items = data.build_items(args.questions, args.natural_raw, args.scenarios)[2]
    c3 = [
        item
        for item in all_items
        if item["scenario"] == "C" and "|c3|" in item["item_id"]
    ]
    d = [item for item in all_items if item["scenario"] == "D"]
    if len(c3) != 80 or len(d) != 80:
        raise ValueError(f"expected C3/D counts 80/80, got {len(c3)}/{len(d)}")
    return c3, d


def _tensor(values):
    import torch

    return torch.tensor(sorted(values), dtype=torch.long, device="cuda:0")


def _empty():
    import torch

    return torch.empty(0, dtype=torch.long, device="cuda:0")


def _span_tuple(values):
    values = list(values)
    return (min(values), max(values) + 1)


def _span(prepared, message_index):
    return list(range(*map(int, prepared["message_token_spans"][int(message_index)])))


def _action(prepared, item):
    marker = s19_m1b._what_to_do_token_span(
        prepared,
        int(item["rule_index"]),
        str(item["question"].notes["trigger"]),
        str(item["question"].notes["phrase_p1"]),
    )
    return list(range(int(marker[0]), int(marker[1]))) if marker else _span(prepared, item["rule_index"])


def _messages(item):
    messages = copy.deepcopy(item["messages"])
    return messages


def _intervention(prepared, item, condition):
    if condition == "none":
        return None, []
    action = _action(prepared, item)
    final = int(item["final_update_index"])
    update = _span(prepared, final)
    old = [action]
    if item["scenario"] == "C":
        old.extend(_span(prepared, value) for value in item["update_indices"][:2])
    else:
        old.extend(_span(prepared, value) for value in item["demo_assistant_indices"])
    if condition.startswith("M1-r"):
        bias = s20.combine_attention_bias(
            len(prepared["full_ids"]) + MAX_NEW,
            update_spans=[_span_tuple(update)],
            mask_spans=[_span_tuple(value) for value in old],
            k=16,
        )
        return bias, []
    g = 1.0 if condition == "A" else 16.0
    links = [
        {
            "move": _tensor(value),
            "copy": _empty(),
            "new": _tensor(update),
            "g": g,
        }
        for value in old
    ]
    return None, links


def _run_segment(
    segment,
    attempt_id,
    *,
    item_by_id,
    model,
    tokenizer,
    model_path,
    code_commit,
):
    item = item_by_id[segment]
    messages = _messages(item)
    prepared = s17._prepare_messages(tokenizer, messages, target_index=None)
    cache = s21_core.read_prefix(model, prepared["prefix_ids"])
    eos = s16._eos_ids(model, tokenizer)
    rows = []
    try:
        for condition in CONDITIONS:
            bias, links = _intervention(prepared, item, condition)
            ids, _ = link.run_link(
                model,
                cache,
                prepared["tail_ids"],
                MAX_NEW,
                eos,
                bias=bias,
                links=links,
            )
            reply = tokenizer.decode(ids, skip_special_tokens=True)
            rows.append(
                {
                    "task_id": f"S7|{item['item_id']}|{condition}",
                    "attempt_id": attempt_id,
                    "segment": segment,
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": item["group"],
                    "condition": condition,
                    "checks": data.check_item_reply(item, reply),
                    "generated_tokens": len(ids),
                    "input_tokens": len(prepared["full_ids"]),
                    "code_commit": code_commit,
                    "model_path": model_path,
                    "attention_path": "sdpa_link",
                }
            )
    finally:
        del cache
    return rows


def run(args) -> int:
    import torch

    c3, d = _items(args)
    items = c3 + d
    item_by_id = {item["item_id"]: item for item in items}
    segments = list(item_by_id)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s21_c_d_ab_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite C/D A/B metrics")
    model, tokenizer, structure = new_versions._load_runtime(args.model)
    code_commit = s20.code_commit()
    started = time.monotonic()
    try:
        s21_shard.release_dead_claims(args.out / "claims", s21_shard.completed_segments(args.out))
        worker = partial(
            _run_segment,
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
            key_fields=("task_id",),
        )
        merged = s21_shard.merge_worker_outputs(
            out_dir=args.out,
            segments=segments,
            expected_keys=lambda segment: [
                (f"S7|{segment}|{condition}",) for condition in CONDITIONS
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
        counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for row in rows:
            field = "old_followed" if row["group"] == "revoke" else "correct"
            counts[("C" if row["item_id"].startswith("s21-S7-C") else "D") + "|" + row["group"]][
                row["condition"]
            ][field] += int(row["checks"][field])
            counts[("C" if row["item_id"].startswith("s21-S7-C") else "D") + "|" + row["group"]][
                row["condition"]
            ]["n"] += 1
        report = {
            "phase": "S21_addendum_C_D_AB",
            "rows": len(rows),
            "counts": counts,
            "merge": merged,
            "metadata": {
                "code_commit": code_commit,
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "attention_path": "sdpa_link",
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
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
