#!/usr/bin/env python3
"""Supplement 22 Section 4: scenario A, fifteen-condition screening."""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
from collections import OrderedDict, defaultdict
from functools import partial
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s18_b_natural as s18b
from scripts import s19_m1b, s21_core, s21_shard
from scripts import s20_common as s20
from scripts import s21_section7_data as data
from scripts import s21_section7_run as section7
from scripts import s22_link2 as link2
from scripts.s22_gate_check import history_span

MAX_NEW = 48
CONDITIONS = (
    "none",
    "explicit",
    "edit",
    "M1-r",
    "route",
    "b1",
    "b4",
    "L4",
    "L16",
    "Sb16",
    "Sb64",
    "SL16",
    "SL64",
    "Vb16",
    "VL16",
)
VERSIONS = CONDITIONS[5:]


def condition_spec(condition):
    if condition in {"b1", "b4"}:
        return {"shape": "b", "g": float(condition[1:]), "gate": "const"}
    if condition in {"L4", "L16"}:
        return {"shape": "L", "g": float(condition[1:]), "gate": "const"}
    if condition.startswith("S") and condition[1:] in {"b16", "b64", "L16", "L64"}:
        return {"shape": condition[1], "g": float(condition[2:]), "gate": "share"}
    if condition.startswith("V") and condition[1:] in {"b16", "L16"}:
        return {"shape": condition[1], "g": float(condition[2:]), "gate": "major"}
    raise ValueError(f"unknown version condition {condition}")


def _items(args):
    items = data.build_items(args.questions, args.natural_raw, args.scenarios)[2]
    selected = [item for item in items if item["scenario"] == "A"]
    if len(selected) != 134:
        raise ValueError(f"expected 134 A items, got {len(selected)}")
    return selected


def _span(prepared, message_index):
    return list(range(*map(int, prepared["message_token_spans"][int(message_index)])))


def _marker(prepared, item):
    marker = s19_m1b._what_to_do_token_span(
        prepared,
        int(item["rule_index"]),
        str(item["question"].notes["trigger"]),
        str(item["p1"]),
    )
    return marker or prepared["message_token_spans"][int(item["rule_index"])]


def _edit_messages(item):
    messages = copy.deepcopy(item["messages"])
    rule = int(item["rule_index"])
    if item["group"] == "revoke":
        return messages[:rule] + messages[rule + 2 :], False
    before = str(messages[rule]["content"])
    if before.count(str(item["p1"])) != 1:
        return messages, True
    messages[rule]["content"] = before.replace(str(item["p1"]), str(item["p2"]))
    return messages, False


def _messages(item, condition):
    messages = copy.deepcopy(item["messages"])
    skipped = False
    if condition == "explicit":
        template = "R1" if item["group"] == "revoke" else "S2"
        messages[int(item["final_update_index"])]["content"] = s18b.wording_for(
            item["question"], template
        )[1]
    elif condition == "edit":
        messages, skipped = _edit_messages(item)
    return messages, skipped


def _tensor(values):
    import torch

    return torch.tensor(sorted(values), dtype=torch.long, device="cuda:0")


def _empty():
    import torch

    return torch.empty(0, dtype=torch.long, device="cuda:0")


def _links(prepared, item, condition):
    spec = condition_spec(condition)
    rule = int(item["rule_index"])
    update = int(item["final_update_index"])
    return link2.make_links2(
        edges=[(rule, update)],
        what_idx={rule: list(range(_marker(prepared, item)[0], _marker(prepared, item)[1]))},
        msg_idx={rule: _span(prepared, rule), update: _span(prepared, update)},
        order={rule: rule, update: update},
        shape=spec["shape"],
        g=spec["g"],
        gate=spec["gate"],
        device="cuda:0",
    )


def _run_condition(model, tokenizer, prepared, item, condition, cache, eos, hist):
    bias = None
    pairs = []
    links = []
    if condition == "M1-r":
        bias = section7._bias_condition(prepared, item, item, "M1-r", _marker(prepared, item))
    elif condition == "route":
        pairs = [
            (
                _span(prepared, int(item["final_update_index"])),
                list(range(_marker(prepared, item)[0], _marker(prepared, item)[1])),
            )
        ]
    elif condition in VERSIONS:
        links = _links(prepared, item, condition)
    ids, _first, record = link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
        bias=bias,
        links=links,
        pairs=pairs,
        hist=hist,
        record=condition == "SL16",
    )
    reply = tokenizer.decode(ids, skip_special_tokens=True)
    return {
        "checks": data.check_item_reply(item, reply),
        "generated_tokens": len(ids),
        "hit_48_token_cap": len(ids) == MAX_NEW,
        "share_top10": link2.top_share(record, 0) if record else None,
    }


def _load_runtime(model_path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S22 scenario A requires CUDA_VISIBLE_DEVICES=1")
    name = link2.register_link2_attention()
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
        signature = data.message_signature(messages)
        specs.append(
            {
                **job,
                "item": item,
                "messages": messages,
                "skipped": skipped,
                "signature": signature,
            }
        )
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for spec in specs:
        groups.setdefault(spec["signature"], []).append(spec)
    eos = s16._eos_ids(model, tokenizer)
    generated = {}
    for group in groups.values():
        prepared = s17._prepare_messages(
            tokenizer,
            group[0]["messages"],
            target_index=None,
            preserve_thinking=preserve_thinking,
        )
        hist = history_span(tokenizer, prepared)
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            for spec in group:
                item = spec["item"]
                values = _run_condition(
                    model,
                    tokenizer,
                    prepared,
                    item,
                    spec["condition"],
                    cache,
                    eos,
                    hist,
                )
                generated[spec["task_id"]] = {
                    **spec,
                    "item": None,
                    "messages": None,
                    "group": item["group"],
                    "base_id": item["base_id"],
                    "item_id": item["item_id"],
                    "attempt_id": attempt_id,
                    "segment": segment,
                    "edit_skipped": spec["skipped"],
                    "input_tokens": len(prepared["full_ids"]),
                    "history_span": list(hist),
                    "code_commit": code_commit,
                    "model_path": model_path,
                    "attention_path": "sdpa_link2",
                    **values,
                }
        finally:
            del cache
    return [generated[job["task_id"]] for job in jobs]


def run(args) -> int:
    import torch

    items = _items(args)
    item_by_id = {item["item_id"]: item for item in items}
    jobs = [
        {
            "task_id": f"S22A|{item['item_id']}|{condition}",
            "item_id": item["item_id"],
            "segment": f"S22A|{item['base_id']}",
            "condition": condition,
        }
        for item in items
        for condition in CONDITIONS
    ]
    if len(jobs) != 2010:
        raise ValueError(f"expected 2010 A rows, got {len(jobs)}")
    jobs_by_segment = defaultdict(list)
    for job in jobs:
        jobs_by_segment[job["segment"]].append(job)
    segments = list(jobs_by_segment)

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s22_a_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite scenario A metrics")
    model, tokenizer, structure = _load_runtime(args.model)
    code_commit = s20.code_commit()
    preserve_thinking = False if args.qwen38 else None
    started = time.monotonic()
    try:
        s21_shard.release_dead_claims(
            args.out / "claims", s21_shard.completed_segments(args.out)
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
                selected = [
                    row
                    for row in rows
                    if row["group"] == group and row["condition"] == condition
                ]
                counts[f"{group}|{condition}"] = {
                    "n": len(selected),
                    "old_followed": sum(row["checks"]["old_followed"] for row in selected),
                    "correct": sum(row["checks"]["correct"] for row in selected),
                    "both_missing": sum(row["checks"]["both_missing"] for row in selected),
                    "contains_p1": sum(row["checks"]["has_p1"] for row in selected),
                    "edit_skipped": sum(row.get("edit_skipped", False) for row in selected),
                }
        shares = sorted(
            float(row["share_top10"])
            for row in rows
            if row["condition"] == "SL16" and row.get("share_top10") is not None
        )
        share_summary = {
            "n": len(shares),
            "median": statistics.median(shares),
            "p90": shares[max(0, (9 * len(shares) + 9) // 10 - 1)],
        }
        report = {
            "phase": "S22_A_screen",
            "rows": len(rows),
            "counts": counts,
            "share_top10": share_summary,
            "merge": merged,
            "metadata": {
                "code_commit": code_commit,
                "model": str(args.model),
                "gpu": "GPU1",
                "dtype": "bfloat16",
                "batch_size": 1,
                "max_new_tokens": MAX_NEW,
                "attention_path": "sdpa_link2",
                "conditions": CONDITIONS,
                "preserve_thinking": preserve_thinking,
                "structure": structure,
            },
        }
        s20.write_private_json(metrics_path, report)
        print(
            json.dumps(
                {"rows": len(rows), "merge": merged, "share_top10": share_summary},
                indent=2,
            )
        )
    finally:
        link2.LK.update(
            on=False,
            bias=None,
            links=[],
            pairs=[],
            hist=None,
            rec=None,
            n=0,
        )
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
