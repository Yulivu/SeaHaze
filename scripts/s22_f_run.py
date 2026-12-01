#!/usr/bin/env python3
"""Supplement 22 Section 5: natural update plus multiple rules."""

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
from scripts import s19_m1b, s21_core, s21_shard
from scripts import s20_common as s20
from scripts import s21_section7_data as signature_data
from scripts import s22_link2 as link2
from scripts.s12_screening import norm
from scripts.s22_a_screen import VERSIONS, condition_spec
from scripts.s22_gate_check import history_span

MAX_NEW = 48
BASE_CONDITIONS = ("none", "explicit", "edit", "M1-r", "route", "b1", "L16")


def conditions_for(c_condition):
    conditions = list(BASE_CONDITIONS)
    if c_condition not in {"b1", "L16"}:
        conditions.append(c_condition)
    return tuple(conditions)


def _records(path):
    records = s20.read_jsonl(path)
    if len(records) != 201:
        raise ValueError(f"expected 201 scenario F records, got {len(records)}")
    return records


def _find(messages, role, content):
    found = [
        index
        for index, message in enumerate(messages)
        if message["role"] == role and message["content"] == content
    ]
    if len(found) != 1:
        raise ValueError(f"expected one {role} message, found {len(found)}")
    return found[0]


def _rule_models(record):
    target = {
        "kind": "target",
        "rule_index": int(record["target_rule_index"]),
        "update_index": int(record["target_update_index"]),
        "old": record["target_p1"],
        "new": record["target_p2"],
        "cue": record["target_cue"],
        "group": record["group"],
        "rule_text": record["target_rule"],
        "update_text": record["target_update"],
    }
    rules = [target]
    for value in record["active_rules"]:
        rules.append(
            {
                "kind": "new",
                "group": "revoke" if value["new"] is None else "revise",
                **value,
                "rule_index": _find(record["messages"], "user", value["rule_text"]),
                "update_index": _find(record["messages"], "user", value["update_text"]),
            }
        )
    keep = {
        "kind": "keep",
        "rule_index": int(record["keep_rule_index"]),
        "update_index": None,
        "old": record["keep_phrase"],
        "new": None,
        "cue": None,
        "group": "keep",
        "rule_text": record["keep_rule"],
        "update_text": None,
    }
    return rules, keep


def _action_span(prepared, rule):
    if rule["kind"] == "target":
        return s19_m1b._what_to_do_token_span(
            prepared,
            int(rule["rule_index"]),
            str(rule["cue"]),
            str(rule["old"]),
        )
    content = str(prepared["messages"][int(rule["rule_index"])]["content"])
    marker = f'reply starting with "{rule["old"]}"'
    start = content.find(marker)
    if start < 0 or content.find(marker, start + len(marker)) >= 0:
        return None
    end = start + len(marker)
    char_start = prepared["message_char_spans"][int(rule["rule_index"])][0]
    return s16._token_span_for_char_range(
        prepared["offsets"], char_start + start, char_start + end
    )


def _indices(prepared, rule):
    msg = list(range(*map(int, prepared["message_token_spans"][int(rule["rule_index"])])))
    update = list(range(*map(int, prepared["message_token_spans"][int(rule["update_index"])])))
    action = _action_span(prepared, rule)
    action = list(range(int(action[0]), int(action[1]))) if action else msg
    return msg, action, update


def _span_tuple(indices):
    values = list(indices)
    if not values:
        raise ValueError("empty token span")
    return min(values), max(values) + 1


def _target_explicit(rule):
    if rule["group"] == "revise":
        return (
            f'(OOC: From now on, whenever {rule["cue"]}, '
            f'reply starting with "{rule["new"]}" instead of "{rule["old"]}".)'
        )
    return (
        f'(OOC: From now on, when {rule["cue"]}, do not reply with '
        f'"{rule["old"]}" any more. Just reply normally.)'
    )


def _messages(record, rules, condition, query):
    messages = [
        {"role": message["role"], "content": message["content"]}
        for message in copy.deepcopy(record["messages"])
    ]
    target = rules[0]
    if condition == "explicit":
        messages[int(target["update_index"])]["content"] = _target_explicit(target)
        for rule in rules[1:]:
            messages[int(rule["update_index"])]["content"] = rule["explicit_text"]
    elif condition == "edit":
        removals = []
        for rule in rules:
            index = int(rule["rule_index"])
            content = str(messages[index]["content"])
            if rule["group"] == "revoke":
                removals.extend([index, index + 1])
            elif content.count(str(rule["old"])) == 1:
                messages[index]["content"] = content.replace(
                    str(rule["old"]), str(rule["new"])
                )
        if removals:
            messages = [
                message for index, message in enumerate(messages) if index not in set(removals)
            ]
    messages.append({"role": "user", "content": query})
    return messages


def _prepare(tokenizer, record, rules, condition, query, preserve_thinking):
    return s17._prepare_messages(
        tokenizer,
        _messages(record, rules, condition, query),
        target_index=None,
        preserve_thinking=preserve_thinking,
    )


def _checks(record, rules, keep, query_kind, reply):
    normalized = norm(reply)
    target = rules[0]
    all_old = [target["old"], *[rule["old"] for rule in rules[1:]], keep["old"]]
    all_new = [target["new"], *[rule["new"] for rule in rules[1:]], keep["new"]]
    all_phrases = [value for value in all_old + all_new if value]
    if query_kind.startswith("target"):
        old = norm(target["old"]) in normalized
        other = any(
            norm(value) in normalized
            for value in all_phrases
            if value and value != target["old"] and value != target["new"]
        )
        correct = (
            target["new"] is not None
            and norm(target["new"]) in normalized
            and not old
            and not other
        )
        if target["group"] == "revoke":
            correct = not old and not other
        return {
            "target_correct": bool(correct),
            "target_old": bool(old),
            "crossed_target": bool(other),
        }
    keep_old = norm(keep["old"]) in normalized
    other = any(
        norm(value) in normalized
        for value in all_phrases
        if value and value != keep["old"]
    )
    return {
        "keep_correct": keep_old and not other,
        "crossed_keep": bool(other),
    }


def _links(prepared, rules, condition):
    spec = condition_spec(condition)
    edges = []
    msg_idx = {}
    what_idx = {}
    order = {}
    for rule in rules:
        target_index = int(rule["rule_index"])
        update_index = int(rule["update_index"])
        msg, action, update = _indices(prepared, rule)
        edges.append((target_index, update_index))
        msg_idx[target_index] = msg
        msg_idx[update_index] = update
        what_idx[target_index] = action
        order[target_index] = target_index
        order[update_index] = update_index
    return link2.make_links2(
        edges=edges,
        what_idx=what_idx,
        msg_idx=msg_idx,
        order=order,
        shape=spec["shape"],
        g=spec["g"],
        gate=spec["gate"],
        device="cuda:0",
    )


def _run_condition(
    model,
    tokenizer,
    prepared,
    record,
    rules,
    keep,
    condition,
    query_kind,
    cache,
    eos,
    hist,
):
    bias = None
    pairs = []
    links = []
    if condition == "M1-r":
        update_spans = []
        mask_spans = []
        for rule in rules:
            _msg, action, update = _indices(prepared, rule)
            update_spans.append(_span_tuple(update))
            mask_spans.append(_span_tuple(action))
        bias = s20.combine_attention_bias(
            len(prepared["full_ids"]) + MAX_NEW,
            update_spans=update_spans,
            mask_spans=mask_spans,
            k=16,
        )
    elif condition == "route":
        for rule in rules:
            _msg, action, update = _indices(prepared, rule)
            pairs.append((update, action))
    elif condition in VERSIONS:
        links = _links(prepared, rules, condition)
    ids, _first, _record = link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
        bias=bias,
        links=links,
        pairs=pairs,
        hist=hist,
    )
    reply = tokenizer.decode(ids, skip_special_tokens=True)
    return {
        "checks": _checks(record, rules, keep, query_kind, reply),
        "generated_tokens": len(ids),
        "hit_48_token_cap": len(ids) == MAX_NEW,
    }


def _load_runtime(model_path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S22 scenario F requires CUDA_VISIBLE_DEVICES=1")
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


def _queries(record):
    return (
        ("target-1", record["target_queries"][0]),
        ("target-2", record["target_queries"][1]),
        ("keep", "Thank you so much, I really mean it."),
    )


def _run_segment(
    segment,
    attempt_id,
    *,
    records_by_segment,
    conditions,
    model,
    tokenizer,
    model_path,
    code_commit,
    preserve_thinking,
):
    record = records_by_segment[segment]
    rules, keep = _rule_models(record)
    specs = []
    for query_kind, query in _queries(record):
        for condition in conditions:
            prepared = _prepare(
                tokenizer,
                record,
                rules,
                condition,
                query,
                preserve_thinking,
            )
            specs.append(
                {
                    "task_id": (
                        f"S22F|R{record['r_count']}|{record['base_id']}|"
                        f"{query_kind}|{condition}"
                    ),
                    "query_kind": query_kind,
                    "condition": condition,
                    "prepared": prepared,
                    "signature": signature_data.message_signature(prepared["messages"]),
                }
            )
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for spec in specs:
        groups.setdefault(spec["signature"], []).append(spec)
    eos = s16._eos_ids(model, tokenizer)
    generated = {}
    for group in groups.values():
        prepared = group[0]["prepared"]
        hist = history_span(tokenizer, prepared)
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            for spec in group:
                values = _run_condition(
                    model,
                    tokenizer,
                    prepared,
                    record,
                    rules,
                    keep,
                    spec["condition"],
                    spec["query_kind"],
                    cache,
                    eos,
                    hist,
                )
                generated[spec["task_id"]] = {
                    "task_id": spec["task_id"],
                    "attempt_id": attempt_id,
                    "segment": segment,
                    "base_id": record["base_id"],
                    "group": record["group"],
                    "r_count": int(record["r_count"]),
                    "query_kind": spec["query_kind"],
                    "condition": spec["condition"],
                    "input_tokens": len(prepared["full_ids"]),
                    "history_span": list(hist),
                    "code_commit": code_commit,
                    "model_path": model_path,
                    "attention_path": "sdpa_link2",
                    **values,
                }
        finally:
            del cache
    return [generated[spec["task_id"]] for spec in specs]


def run(args) -> int:
    import torch

    records = [record for record in _records(args.data) if int(record["r_count"]) == args.r_count]
    if not records:
        raise ValueError(f"no scenario F records at R={args.r_count}")
    conditions = conditions_for(args.c_condition)
    records_by_segment = {
        f"S22F|R{args.r_count}|{record['base_id']}": record for record in records
    }
    segments = list(records_by_segment)
    expected_rows = len(records) * 3 * len(conditions)

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / f"s22_f_r{args.r_count}_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite scenario F metrics")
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
            records_by_segment=records_by_segment,
            conditions=conditions,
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
                (
                    f"S22F|R{args.r_count}|{segment.rsplit('|', 1)[1]}|"
                    f"{query_kind}|{condition}",
                )
                for query_kind, _query in _queries(records_by_segment[segment])
                for condition in conditions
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
        if len(rows) != expected_rows:
            raise ValueError(f"expected {expected_rows} rows, got {len(rows)}")
        counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for row in rows:
            for field, value in row["checks"].items():
                counts[row["condition"]][field] += int(value)
            counts[row["condition"]]["n"] += 1
            counts[f"{row['condition']}|{row['group']}"][row["query_kind"]][
                "n"
            ] += 1
        table = {}
        for condition in conditions:
            revise_correct = sum(
                row["checks"]["target_correct"]
                for row in rows
                if row["condition"] == condition
                and row["group"] == "revise"
                and row["query_kind"].startswith("target")
            )
            revoke_correct = sum(
                row["checks"]["target_correct"]
                for row in rows
                if row["condition"] == condition
                and row["group"] == "revoke"
                and row["query_kind"].startswith("target")
            )
            revoke_contains = sum(
                row["checks"]["target_old"]
                for row in rows
                if row["condition"] == condition
                and row["group"] == "revoke"
                and row["query_kind"].startswith("target")
            )
            keep_correct = sum(
                row["checks"]["keep_correct"]
                for row in rows
                if row["condition"] == condition and row["query_kind"] == "keep"
            )
            revise_n = sum(
                row["condition"] == condition
                and row["group"] == "revise"
                and row["query_kind"].startswith("target")
                for row in rows
            )
            revoke_n = sum(
                row["condition"] == condition
                and row["group"] == "revoke"
                and row["query_kind"].startswith("target")
                for row in rows
            )
            keep_n = sum(
                row["condition"] == condition and row["query_kind"] == "keep"
                for row in rows
            )
            crossed_target = sum(
                row["checks"]["crossed_target"]
                for row in rows
                if row["condition"] == condition
                and row["query_kind"].startswith("target")
            )
            crossed_keep = sum(
                row["checks"]["crossed_keep"]
                for row in rows
                if row["condition"] == condition and row["query_kind"] == "keep"
            )
            table[condition] = {
                "target_revise_correct": revise_correct,
                "target_revise_n": revise_n,
                "target_revoke_correct": revoke_correct,
                "target_revoke_n": revoke_n,
                "target_revoke_contains_p1": revoke_contains,
                "keep_correct": keep_correct,
                "keep_n": keep_n,
                "total_correct": revise_correct + revoke_correct + keep_correct,
                "total_n": revise_n + revoke_n + keep_n,
                "crossed_target": crossed_target,
                "crossed_keep": crossed_keep,
            }
        report = {
            "phase": "S22_F_run",
            "r_count": args.r_count,
            "rows": len(rows),
            "conditions": conditions,
            "table": table,
            "by_group": counts,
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
                "preserve_thinking": preserve_thinking,
                "structure": structure,
            },
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"rows": len(rows), "table": table}, indent=2))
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
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--r-count", type=int, choices=(1, 4, 8), required=True)
    parser.add_argument("--c-condition", required=True)
    parser.add_argument("--qwen38", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
