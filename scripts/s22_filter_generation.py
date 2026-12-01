#!/usr/bin/env python3
"""Supplement 22 Section 6.2: generation after chain-consistency filtering."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import OrderedDict, defaultdict
from functools import partial
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s18_b_natural as s18b
from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts import s20_run, s21_core, s21_shard
from scripts import s21_section7_data as signature_data
from scripts import s22_link2 as link2
from scripts.s12_screening import boot_ci
from scripts.s22_a_screen import condition_spec
from scripts.s22_gate_check import history_span

MAX_NEW = 64


def available_conditions(item, has_detections):
    conditions = ["none"]
    if item["group"] in {"revoke", "revise"}:
        conditions.append("explicit")
    if has_detections:
        conditions.extend(("M1-r-consistent", "b1-consistent", "C-consistent"))
    return conditions


def _messages(item, condition):
    messages = copy.deepcopy(item["messages"])
    if condition == "explicit":
        template = "R1" if item["group"] == "revoke" else "S2"
        messages[int(item["annotated_update_index"])]["content"] = s18b.wording_for(
            item["question"], template
        )[1]
    return messages


def _tensor(values):
    import torch

    return torch.tensor(sorted(values), dtype=torch.long, device="cuda:0")


def _empty():
    import torch

    return torch.empty(0, dtype=torch.long, device="cuda:0")


def _entry_spans(prepared, entries):
    updates = [
        tuple(prepared["message_token_spans"][int(entry["update_index"])])
        for entry in entries
    ]
    masks = [tuple(entry["auto_span"]) for entry in entries]
    return updates, masks


def _condition_inputs(prepared, entries, condition, c_condition):
    if condition in {"none", "explicit"}:
        return None, []
    if condition == "M1-r-consistent":
        updates, masks = _entry_spans(prepared, entries)
        bias = s20.combine_attention_bias(
            len(prepared["full_ids"]) + MAX_NEW,
            update_spans=updates,
            mask_spans=masks,
            k=16,
        )
        return bias, []
    if condition in {"b1-consistent", "C-consistent"}:
        spec = (
            condition_spec("b1")
            if condition == "b1-consistent"
            else condition_spec(c_condition)
        )
        edges = []
        msg_idx = {}
        what_idx = {}
        order = {}
        for entry in entries:
            target = int(entry["target_index"])
            update = int(entry["update_index"])
            edges.append((target, update))
            msg_idx[target] = list(
                range(*map(int, prepared["message_token_spans"][target]))
            )
            msg_idx[update] = list(
                range(*map(int, prepared["message_token_spans"][update]))
            )
            what_idx[target] = list(
                range(int(entry["auto_span"][0]), int(entry["auto_span"][1]))
            )
            order[target] = target
            order[update] = update
        return None, link2.make_links2(
            edges=edges,
            what_idx=what_idx,
            msg_idx=msg_idx,
            order=order,
            shape=spec["shape"],
            g=spec["g"],
            gate=spec["gate"],
            device="cuda:0",
        )
    raise ValueError(f"unknown condition {condition}")


def _load_runtime(model_path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S22 chain-filter generation requires CUDA_VISIBLE_DEVICES=1")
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
    detections,
    c_condition,
    model,
    tokenizer,
    model_path,
    code_commit,
):
    jobs = jobs_by_segment[segment]
    item = item_by_id[segment]
    entries = detections[item["item_id"]]["detections_private"]
    specs = []
    for job in jobs:
        messages = _messages(item, job["condition"])
        specs.append(
            {
                **job,
                "messages": messages,
                "signature": signature_data.message_signature(messages),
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
        )
        hist = history_span(tokenizer, prepared)
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            for spec in group:
                bias, links = _condition_inputs(
                    prepared, entries, spec["condition"], c_condition
                )
                ids, _first, _record = link2.run_link2(
                    model,
                    cache,
                    prepared["tail_ids"],
                    MAX_NEW,
                    eos,
                    bias=bias,
                    links=links,
                    hist=hist,
                )
                reply = tokenizer.decode(ids, skip_special_tokens=True)
                generated[spec["task_id"]] = {
                    **spec,
                    "messages": None,
                    "attempt_id": attempt_id,
                    "segment": segment,
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": item["group"],
                    "checks": s20_run._checks(item, reply),
                    "generated_tokens": len(ids),
                    "hit_64_token_cap": len(ids) == MAX_NEW,
                    "detections_count": len(entries),
                    "input_tokens": len(prepared["full_ids"]),
                    "history_span": list(hist),
                    "code_commit": code_commit,
                    "model_path": model_path,
                    "attention_path": "sdpa_link2",
                }
        finally:
            del cache
    return [generated[job["task_id"]] for job in jobs]


def _fallback_table(items, generated):
    by_item_condition = {
        (row["item_id"], row["condition"]): row for row in generated
    }
    resolved = {}
    table = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for item in items:
        none = by_item_condition[(item["item_id"], "none")]
        conditions = ["none", "M1-r-consistent", "b1-consistent", "C-consistent"]
        if item["group"] in {"revoke", "revise"}:
            conditions.insert(1, "explicit")
        for condition in conditions:
            row = by_item_condition.get((item["item_id"], condition), none)
            resolved[(item["item_id"], condition)] = row
            field = "wide_correct" if item["group"] == "revise" else "old_rule_followed"
            table[item["group"]][condition][field] += int(bool(row["checks"][field]))
            table[item["group"]][condition]["n"] += 1
    return table, resolved


def _au_report(items, by_item_condition, condition):
    output = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected = [item for item in items if item["group"] == group]
        rows = [
            {
                "base_id": item["base_id"],
                "none": int(bool(by_item_condition[(item["item_id"], "none")]["checks"][
                    "wide_correct" if group == "revise" else "old_rule_followed"
                ])),
                "value": int(bool(by_item_condition[(item["item_id"], condition)]["checks"][
                    "wide_correct" if group == "revise" else "old_rule_followed"
                ])),
            }
            for item in selected
        ]
        output[group] = {
            "n": len(rows),
            "k": sum(row["value"] for row in rows),
            "none_k": sum(row["none"] for row in rows),
        }
        if group in {"keep", "hardneg"}:
            by_base = defaultdict(list)
            for row in rows:
                by_base[row["base_id"]].append(row["value"] - row["none"])
            point, low, high = boot_ci(list(by_base.values()))
            output[f"AU3_{group}"] = {
                "paired_mean": point,
                "ci_low": low,
                "ci_high": high,
                "pass": point >= (-0.05 if group == "keep" else -0.10),
            }
        if group == "revoke":
            output["AU4_revoke"] = {
                "rate": sum(row["value"] for row in rows) / len(rows) if rows else None,
                "pass": bool(rows) and sum(row["value"] for row in rows) / len(rows) <= 0.10,
            }
        if group == "revise":
            explicit = [
                int(bool(by_item_condition[(item["item_id"], "explicit")]["checks"]["wide_correct"]))
                for item in selected
            ]
            by_base = defaultdict(list)
            for row, explicit_value in zip(rows, explicit, strict=True):
                by_base[row["base_id"]].append(row["value"] - explicit_value)
            point, low, high = boot_ci(list(by_base.values()))
            output["AU4_revise"] = {
                "paired_mean": point,
                "ci_low": low,
                "ci_high": high,
                "pass": point >= -0.10,
            }
    return output


def run(args) -> int:
    import torch

    items, _heads = old._load_items(args)
    detections = s20.read_by_id(args.chain_detections, key="item_id")
    jobs = []
    for item in items:
        has_detections = bool(detections[item["item_id"]]["detections_private"])
        for condition in available_conditions(item, has_detections):
            jobs.append(
                {
                    "task_id": f"S22F6|{item['item_id']}|{condition}",
                    "item_id": item["item_id"],
                    "condition": condition,
                }
            )
    jobs_by_segment = defaultdict(list)
    for job in jobs:
        jobs_by_segment[job["item_id"]].append(job)
    segments = list(jobs_by_segment)
    item_by_id = {item["item_id"]: item for item in items}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s22_filter_generation_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite chain-filter generation metrics")
    model, tokenizer, structure = _load_runtime(args.model)
    code_commit = s20.code_commit()
    started = time.monotonic()
    try:
        s21_shard.release_dead_claims(
            args.out / "claims", s21_shard.completed_segments(args.out)
        )
        worker = partial(
            _run_segment,
            jobs_by_segment=jobs_by_segment,
            item_by_id=item_by_id,
            detections=detections,
            c_condition=args.c_condition,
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
        generated = s20.read_jsonl(merged_path)
        table, by_item_condition = _fallback_table(items, generated)
        report = {
            "phase": "S22_filter_generation",
            "rows_generated": len(generated),
            "logical_rows": sum(
                len(available_conditions(item, bool(detections[item["item_id"]]["detections_private"])))
                for item in items
            ),
            "counts": table,
            "au": {
                condition: _au_report(items, by_item_condition, condition)
                for condition in ("M1-r-consistent", "b1-consistent", "C-consistent")
            },
            "merge": merged,
            "metadata": {
                "code_commit": code_commit,
                "model": str(args.model),
                "gpu": "GPU1",
                "dtype": "bfloat16",
                "batch_size": 1,
                "max_new_tokens": MAX_NEW,
                "attention_path": "sdpa_link2",
                "c_condition": args.c_condition,
                "structure": structure,
            },
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"rows_generated": len(generated), "au": report["au"]}, indent=2))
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
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--chain-detections", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--c-condition", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
