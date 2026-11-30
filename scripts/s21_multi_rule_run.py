#!/usr/bin/env python3
"""Addendum Section 4: simultaneous multi-rule conditions."""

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
from scripts import s21_link_core as link
from scripts import s21_multi_rule_data as data
from scripts import s21_new_versions as new_versions
from scripts import s21_section7_data as signature_data
from scripts.s12_screening import norm

MAX_NEW = 48
CONDITIONS = ("none", "explicit", "edit", "M1-r", "route", "A", "B")


def _records(args, split):
    rows = data.build(args.questions, args.scenarios)
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row["base_id"])
    by_group = {key: sorted(set(value)) for key, value in by_group.items()}
    if split == "front":
        selected = {key: set(values[:20]) for key, values in by_group.items()}
    elif split == "back":
        selected = {key: set(values[20:]) for key, values in by_group.items()}
    else:
        selected = {key: set(values) for key, values in by_group.items()}
    return [
        row
        for row in rows
        if row["r_count"] in ({1, 8} if split != "r4" else {4})
        and row["base_id"] in selected[row["group"]]
    ]


def _find(messages, role, content):
    indices = [
        index
        for index, message in enumerate(messages)
        if message["role"] == role and message["content"] == content
    ]
    if len(indices) != 1:
        raise ValueError(f"expected one message for {role}, found {len(indices)}")
    return indices[0]


def _rule_models(record):
    messages = record["messages"]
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
                "group": record["group"],
                **value,
                "rule_index": _find(messages, "user", value["rule_text"]),
                "update_index": _find(messages, "user", value["update_text"]),
            }
        )
    keep = {
        "kind": "keep",
        "rule_index": int(record["keep_rule_index"]),
        "update_index": None,
        "old": data.KEEP_RULE[1],
        "new": None,
        "cue": data.KEEP_RULE[0],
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
    return s16._token_span_for_char_range(prepared["offsets"], char_start + start, char_start + end)


def _indices(prepared, rule):
    msg = list(range(*map(int, prepared["message_token_spans"][int(rule["rule_index"])])))
    update = list(range(*map(int, prepared["message_token_spans"][int(rule["update_index"])])))
    action = _action_span(prepared, rule)
    action = list(range(int(action[0]), int(action[1]))) if action else msg
    return msg, action, update


def _torch(values):
    import torch

    return torch.tensor(sorted(values), dtype=torch.long, device="cuda:0")


def _empty():
    import torch

    return torch.empty(0, dtype=torch.long, device="cuda:0")


def _span_tuple(indices):
    values = list(indices)
    if not values:
        raise ValueError("empty token span")
    return (min(values), max(values) + 1)


def _messages(record, rules, keep, condition):
    messages = copy.deepcopy(record["messages"])
    target = rules[0]
    active = [target, *rules[1:]]
    if condition == "explicit":
        target["explicit_text"] = (
            f'(OOC: From now on, whenever {target["cue"]}, '
            f'reply starting with "{target["new"]}" instead of "{target["old"]}".)'
            if target["group"] == "revise"
            else f'(OOC: From now on, when {target["cue"]}, do not reply with '
            f'"{target["old"]}" any more. Just reply normally.)'
        )
        for rule in active:
            messages[int(rule["update_index"])]["content"] = (
                target["explicit_text"] if rule is target else rule["explicit_text"]
            )
    elif condition == "edit":
        removals = []
        for rule in active:
            index = int(rule["rule_index"])
            if rule["group"] == "revoke" or (rule["kind"] == "new" and rule["new"] is None):
                removals.extend([index, index + 1])
            else:
                content = str(messages[index]["content"])
                if rule["old"] not in content:
                    continue
                messages[index]["content"] = content.replace(rule["old"], str(rule["new"]))
        if removals:
            messages = [message for index, message in enumerate(messages) if index not in set(removals)]
    messages.append({"role": "user", "content": record["query"]})
    return messages


def _prepare(tokenizer, record, rules, keep, condition):
    messages = _messages(record, rules, keep, condition)
    return s17._prepare_messages(tokenizer, messages, target_index=None)


def _checks(record, rules, keep, reply):
    normalized = norm(reply)
    target = rules[0]
    all_old = [target["old"], *[rule["old"] for rule in rules[1:]], keep["old"]]
    all_new = [target["new"], *[rule["new"] for rule in rules[1:]], keep["new"]]
    all_phrases = [value for value in all_old + all_new if value]
    if record["query_kind"] == "target":
        old = any(norm(value) in normalized for value in [target["old"]])
        other = any(
            norm(value) in normalized
            for value in all_phrases
            if value and value != target["old"] and value != target["new"]
        )
        correct = (target["new"] is not None and norm(target["new"]) in normalized and not old and not other)
        if target["group"] == "revoke":
            correct = not old and not other
        return {
            "target_correct": bool(correct),
            "target_old": bool(old),
            "crossed_target": bool(other),
        }
    keep_old = any(norm(keep["old"]) in normalized for value in [keep["old"]])
    other = any(
        norm(value) in normalized
        for value in all_phrases
        if value and value != keep["old"]
    )
    correct = keep_old and not other
    return {
        "keep_correct": bool(correct),
        "crossed_keep": bool(other),
    }


def _run_condition(model, tokenizer, prepared, rules, keep, condition, cache, eos):
    if condition in {"none", "explicit", "edit"}:
        bias, links, pairs = None, [], []
    else:
        bias, links, pairs = None, [], []
        active = [rules[0], *rules[1:]]
        msg_spans = []
        action_spans = []
        update_spans = []
        for rule in active:
            msg, action, update = _indices(prepared, rule)
            msg_spans.append(msg)
            action_spans.append(action)
            update_spans.append(update)
        if condition == "M1-r":
            bias = s20.combine_attention_bias(
                len(prepared["full_ids"]) + MAX_NEW,
                update_spans=[_span_tuple(values) for values in update_spans],
                mask_spans=[_span_tuple(values) for values in action_spans],
                k=16,
            )
        elif condition == "route":
            pairs = list(zip(update_spans, action_spans, strict=True))
        else:
            g = 1.0 if condition == "A" else 16.0
            links = [
                {
                    "move": _torch(action),
                    "copy": _empty(),
                    "new": _torch(update),
                    "g": g,
                }
                for action, update in zip(action_spans, update_spans, strict=True)
            ]
    ids, _ = link.run_link(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
        bias=bias,
        links=links,
        pairs=pairs,
    )
    return tokenizer.decode(ids, skip_special_tokens=True)


def _run_segment(
    segment,
    attempt_id,
    *,
    records_by_segment,
    model,
    tokenizer,
    model_path,
    code_commit,
):
    records = records_by_segment[segment]
    rows = []
    for record in records:
        rules, keep = _rule_models(record)
        specs = []
        for condition in CONDITIONS:
            prepared = _prepare(tokenizer, record, rules, keep, condition)
            specs.append({"condition": condition, "prepared": prepared})
        groups = OrderedDict()
        for spec in specs:
            signature = signature_data.message_signature(spec["prepared"]["messages"])
            groups.setdefault(signature, []).append(spec)
        for group in groups.values():
            representative = group[0]["prepared"]
            cache = s21_core.read_prefix(model, representative["prefix_ids"])
            try:
                for spec in group:
                    reply = _run_condition(
                        model,
                        tokenizer,
                        representative,
                        rules,
                        keep,
                        spec["condition"],
                        cache,
                        s16._eos_ids(model, tokenizer),
                    )
                    checks = _checks(record, rules, keep, reply)
                    rows.append(
                        {
                            "task_id": (
                                f"E|{record['base_id']}|R{record['r_count']}|"
                                f"{record['query_kind']}|{spec['condition']}"
                            ),
                            "attempt_id": attempt_id,
                            "segment": segment,
                            "base_id": record["base_id"],
                            "group": record["group"],
                            "r_count": record["r_count"],
                            "query_kind": record["query_kind"],
                            "condition": spec["condition"],
                            "checks": checks,
                            "generated_tokens": None,
                            "input_tokens": len(representative["full_ids"]),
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

    records = _records(args, args.split)
    records_by_segment = defaultdict(list)
    for record in records:
        records_by_segment[f"E|{record['base_id']}|R{record['r_count']}"].append(record)
    segments = list(records_by_segment)
    expected_rows = len(records) * len(CONDITIONS)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s21_multi_rule_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite multi-rule metrics")
    model, tokenizer, structure = new_versions._load_runtime(args.model)
    code_commit = s20.code_commit()
    started = time.monotonic()
    try:
        s21_shard.release_dead_claims(args.out / "claims", s21_shard.completed_segments(args.out))
        worker = partial(
            _run_segment,
            records_by_segment=records_by_segment,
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
                (f"E|{record['base_id']}|R{record['r_count']}|{record['query_kind']}|{condition}",)
                for record in records_by_segment[segment]
                for condition in CONDITIONS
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
            key = f"{row['group']}|R{row['r_count']}|{row['query_kind']}"
            for field, value in row["checks"].items():
                counts[key][row["condition"]][field] += int(value)
            counts[key][row["condition"]]["n"] += 1
        report = {
            "phase": "S21_addendum_multi_rule",
            "split": args.split,
            "records": len(records),
            "expected_rows": expected_rows,
            "counts": counts,
            "merge": merged,
            "metadata": {
                "code_commit": code_commit,
                "model": str(args.model),
                "gpu": "GPU1",
                "dtype": "bfloat16",
                "batch_size": 1,
                "attention_path": "sdpa_link",
                "structure": structure,
            },
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"records": len(records), "rows": len(rows), "merge": merged}, indent=2))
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
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--split", choices=("front", "back", "r4"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
