#!/usr/bin/env python3
"""Supplement 22 Section 4: scenario E, fifteen-condition screening."""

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
from scripts import s19_m1b, s21_core, s21_shard
from scripts import s20_common as s20
from scripts import s21_multi_rule_data as data
from scripts import s21_section7_data as signature_data
from scripts import s22_link2 as link2
from scripts.s12_screening import norm
from scripts.s22_a_screen import CONDITIONS, VERSIONS, condition_spec
from scripts.s22_gate_check import history_span

MAX_NEW = 48
R_COUNT = 8


def _records(args):
    rows = data.build(args.questions, args.scenarios)
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row["base_id"])
    by_group = {key: sorted(set(value))[:20] for key, value in by_group.items()}
    selected = [
        row
        for row in rows
        if row["r_count"] == R_COUNT and row["base_id"] in set(by_group[row["group"]])
    ]
    if len(selected) != 80:
        raise ValueError(f"expected 80 front-half records, got {len(selected)}")
    return selected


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
                "group": "revoke" if value["new"] is None else "revise",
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


def _messages(record, rules, condition):
    messages = copy.deepcopy(record["messages"])
    target = rules[0]
    if condition == "explicit":
        explicit = _target_explicit(target)
        messages[int(target["update_index"])]["content"] = explicit
        for rule in rules[1:]:
            messages[int(rule["update_index"])]["content"] = rule["explicit_text"]
    elif condition == "edit":
        removals = []
        for rule in rules:
            index = int(rule["rule_index"])
            if rule["group"] == "revoke" or (rule["kind"] == "new" and rule["new"] is None):
                removals.extend([index, index + 1])
            elif str(rule["old"]) in str(messages[index]["content"]):
                messages[index]["content"] = str(messages[index]["content"]).replace(
                    str(rule["old"]), str(rule["new"])
                )
        if removals:
            messages = [
                message for index, message in enumerate(messages) if index not in set(removals)
            ]
    messages.append({"role": "user", "content": record["query"]})
    return messages


def _prepare(tokenizer, record, rules, condition, preserve_thinking):
    return s17._prepare_messages(
        tokenizer,
        _messages(record, rules, condition),
        target_index=None,
        preserve_thinking=preserve_thinking,
    )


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
    ids, _first, record_values = link2.run_link2(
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
    link_shares = (
        [link2.top_share(record_values, index) for index in range(len(links))]
        if record_values is not None
        else None
    )
    return {
        "checks": _checks(record, rules, keep, reply),
        "generated_tokens": len(ids),
        "hit_48_token_cap": len(ids) == MAX_NEW,
        "share_top10_by_link": link_shares,
    }


def _load_runtime(model_path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S22 scenario E requires CUDA_VISIBLE_DEVICES=1")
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
    record_by_segment,
    model,
    tokenizer,
    model_path,
    code_commit,
    preserve_thinking,
):
    jobs = jobs_by_segment[segment]
    record = record_by_segment[segment]
    rules, keep = _rule_models(record)
    specs = []
    for job in jobs:
        prepared = _prepare(tokenizer, record, rules, job["condition"], preserve_thinking)
        specs.append(
            {
                **job,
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
                    cache,
                    eos,
                    hist,
                )
                generated[spec["task_id"]] = {
                    **spec,
                    "prepared": None,
                    "attempt_id": attempt_id,
                    "segment": segment,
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

    records = _records(args)
    record_by_segment = {
        f"S22E|R{R_COUNT}|{record['base_id']}|{record['query_kind']}": record
        for record in records
    }
    jobs_by_segment = defaultdict(list)
    for record in records:
        segment = f"S22E|R{R_COUNT}|{record['base_id']}|{record['query_kind']}"
        for condition in CONDITIONS:
            jobs_by_segment[segment].append(
                {
                    "task_id": (
                        f"S22E|R{R_COUNT}|{record['base_id']}|"
                        f"{record['query_kind']}|{condition}"
                    ),
                    "condition": condition,
                    "record_key": (
                        f"R{R_COUNT}|{record['base_id']}|{record['query_kind']}"
                    ),
                }
            )
    segments = list(jobs_by_segment)
    if sum(len(value) for value in jobs_by_segment.values()) != 1200:
        raise ValueError("scenario E expected 1200 rows")

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s22_e_metrics.json"
    merged_path = args.out / "responses_merged_private.jsonl"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite scenario E metrics")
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
            record_by_segment=record_by_segment,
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
        counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for row in rows:
            query_kind = row["record_key"].rsplit("|", 1)[1]
            record = record_by_segment[row["segment"]]
            key = f"{record['group']}|R{R_COUNT}|{query_kind}"
            for field, value in row["checks"].items():
                counts[key][row["condition"]][field] += int(value)
            counts[key][row["condition"]]["n"] += 1

        share_values = defaultdict(list)
        for row in rows:
            if row["condition"] != "SL16":
                continue
            values = row["share_top10_by_link"]
            if not values:
                continue
            query_kind = row["record_key"].rsplit("|", 1)[1]
            if query_kind == "target":
                share_values["target_rule"].append(values[0])
                share_values["target_other_max"].append(max(values[1:]))
            else:
                share_values["keep_all_max"].append(max(values))
        share_summary = {
            key: {"n": len(values), "median": statistics.median(values)}
            for key, values in share_values.items()
        }
        report = {
            "phase": "S22_E_screen",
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
                "r_count": R_COUNT,
                "base_segments": 40,
                "query_segments": 80,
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
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qwen38", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
