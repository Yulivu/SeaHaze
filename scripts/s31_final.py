#!/usr/bin/env python3
"""Supplement 31 Section 6: final test on the untouched sealed set."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s19_m1b, s21_core, s29_methods, s30_final, s31_version
from scripts import s20_common as s20
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto
from seahaze.persistence import question_from_dict

GROUPS = ("keep", "hardneg", "revoke", "revise")
AUTO_CONDITIONS = (
    "rewrite-auto",
    "M1-r-auto",
    "CICM-original-auto",
    "CICM-extended-auto",
    "InstABoost-auto",
    "VS-inf-auto",
    "OURS-auto",
)
CONDITIONS = ("none", "explicit", *AUTO_CONDITIONS, "OURS-given")


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _load_items(path: Path, expected: int):
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        item["question"] = question_from_dict(item["question"])
        if item["group"] in {"revoke", "revise"}:
            item["annotated_update_index"] = int(item["update_index"])
        items.append(item)
    if expected and len(items) != expected:
        raise ValueError(f"expected {expected} sealed items, got {len(items)}")
    return items


def _load_jsonl(path: Path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _detections(path: Path):
    output = defaultdict(list)
    for row in _load_jsonl(path):
        for entry in row.get("detections_private", []):
            normalized = dict(entry)
            normalized.setdefault(
                "rank", int(entry.get("target_rank", 999))
            )
            output[row["item_id"]].append(normalized)
    return dict(output)


def _given_rule(prepared, item):
    target = int(item["rule_index"])
    update = int(item["annotated_update_index"])
    question = item["question"]
    action = s19_m1b._what_to_do_token_span(
        prepared,
        target,
        str(question.notes["trigger"]),
        str(question.notes["phrase_p1"]),
    )
    if action is None:
        action = prepared["message_token_spans"][target]
    return {
        "rule_index": target,
        "update_index": update,
        "action": list(range(int(action[0]), int(action[1]))),
        "msg": list(range(*prepared["message_token_spans"][target])),
        "update": list(range(*prepared["message_token_spans"][update])),
    }


def _score_lookup(entries, rule):
    for entry in entries:
        if (
            int(entry["target_index"]) == int(rule["rule_index"])
            and int(entry["update_index"]) == int(rule["update_index"])
        ):
            return float(entry["s"])
    return None


def _ratio_plan(name, rules, entries, s_hi):
    """Return per-rule ratios and g for a frozen VS/OURS setting."""
    finite = math.exp(2)
    if name in {"VS-inf", "VS-inf-auto", "OURS-inf"}:
        return [math.inf for _rule in rules], 1
    if name in {"VS-e4", "OURS-e4"}:
        return [math.exp(4) for _rule in rules], 1
    if name in {"VS-e2", "OURS-e2"}:
        return [finite for _rule in rules], 1
    if name in {"VS-graded", "OURS-graded"}:
        return (
            [
                math.inf
                if (_score_lookup(entries, rule) or 0.0) >= s_hi
                else finite
                for rule in rules
            ],
            1,
        )
    raise ValueError(f"unknown frozen VS setting: {name}")


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S31 final run requires CUDA_VISIBLE_DEVICES=1")
    items = _load_items(args.items, args.expected_items)
    detections = _detections(args.detections)
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    ours_name = str(freeze["ours"])
    ours_g = int(freeze.get("g", 1))
    s_hi = float(freeze["s_hi"])
    grid = json.loads(args.cicm_grid.read_text(encoding="utf-8"))
    original_name = str(grid["original"]["selected"])
    cicm_original = s30_final._parse_cicm_original(original_name)
    head_payload = json.loads(args.head_selection.read_text(encoding="utf-8"))
    heads = list(head_payload["ranking"][: cicm_original[0]])
    if len(heads) != cicm_original[0]:
        raise ValueError("CICM original has more heads than the frozen ranking")
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    attention = defaultdict(list)
    try:
        rewrites_by_item, rewrite_rows = s30_final._rewrite_rows(
            model, tokenizer, items, detections, args.out
        )
        for index, item in enumerate(items, start=1):
            entries = detections.get(item["item_id"], [])
            conditions = ["none", *AUTO_CONDITIONS]
            if item["group"] in {"revoke", "revise"}:
                conditions.append("explicit")
                conditions.append("OURS-given")
            pending = [
                condition
                for condition in conditions
                if not (
                    rows_dir
                    / f"{index - 1:03d}_{auto._safe(condition)}.json"
                ).exists()
            ]
            if not pending:
                continue
            base = s20_final_prepare(tokenizer, item)
            base_cache = s29_methods._build_normal_prefix_cache(
                model, base["prefix_ids"]
            )
            rules = auto._rules(base, entries) if entries else []
            cicm_store = None
            if entries and any(
                condition in pending
                for condition in ("CICM-original-auto", "CICM-extended-auto")
            ):
                cicm_store = s29_methods._capture_logit_store(
                    model,
                    base,
                    s29_methods._capture_spans(base, rules),
                    prefix_cache=base_cache,
                )
            none_row = None
            for condition in conditions:
                path = (
                    rows_dir
                    / f"{index - 1:03d}_{auto._safe(condition)}.json"
                )
                if path.exists():
                    if condition == "none":
                        none_row = json.loads(path.read_text(encoding="utf-8"))
                    continue
                if condition in AUTO_CONDITIONS and not entries:
                    if none_row is None:
                        none_row = _generate(
                            model=model,
                            tokenizer=tokenizer,
                            item=item,
                            condition="none",
                            entries=[],
                            rules=[],
                            rewrites=[],
                            eos=eos,
                            base=base,
                            base_cache=base_cache,
                            cicm_store=None,
                            cicm_original=cicm_original,
                            ours_name=None,
                            ours_g=1,
                            full_layers=full_layers,
                            heads=heads,
                            s_hi=s_hi,
                        )[0]
                        _save(
                            rows_dir
                            / f"{index - 1:03d}_{auto._safe('none')}.json",
                            none_row,
                        )
                    row = s30_final._fallback(none_row, condition)
                    _save(path, row)
                    continue
                row, record = _generate(
                    model=model,
                    tokenizer=tokenizer,
                    item=item,
                    condition=condition,
                    entries=entries,
                    rules=rules,
                    rewrites=rewrites_by_item.get(item["item_id"], []),
                    eos=eos,
                    base=base,
                    base_cache=base_cache,
                    cicm_store=cicm_store,
                    cicm_original=cicm_original,
                    ours_name=ours_name,
                    ours_g=ours_g,
                    full_layers=full_layers,
                    heads=heads,
                    s_hi=s_hi,
                )
                if condition == "none":
                    none_row = row
                _save(path, row)
                if record:
                    summary = _attention_summary(record)
                    if summary is not None:
                        attention[condition].append(summary)
            del base_cache, base, cicm_store
            if index % 10 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "S31_final",
                            "completed_items": index,
                            "total_items": len(items),
                            "physical_rows": len(list(rows_dir.glob("*.json"))),
                        }
                    ),
                    flush=True,
                )
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        merged = args.out / "responses_private.jsonl"
        with merged.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(
                    json.dumps(
                        row, ensure_ascii=False, separators=(",", ":")
                    )
                    + "\n"
                )
        report = {
            "phase": "S31_final_run",
            "items": len(items),
            "conditions": list(CONDITIONS),
            "physical_rows": len(rows),
            "fallback_rows": sum(
                row.get("copied_from") == "none" for row in rows
            ),
            "ours": ours_name,
            "ours_g": ours_g,
            "attention": {
                condition: {
                    "old_before": statistics.fmean(
                        row["old_before"] for row in values
                    ),
                    "new_before": statistics.fmean(
                        row["new_before"] for row in values
                    ),
                    "other_before": statistics.fmean(
                        row["other_before"] for row in values
                    ),
                    "old_after": statistics.fmean(
                        row["old_after"] for row in values
                    ),
                    "new_after": statistics.fmean(
                        row["new_after"] for row in values
                    ),
                    "other_after": statistics.fmean(
                        row["other_after"] for row in values
                    ),
                    "items": len(values),
                }
                for condition, values in attention.items()
            },
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "greedy": True,
                "dtype": "bfloat16",
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        _save(args.out / "s31_final_metrics.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def s20_final_prepare(tokenizer, item):
    return s30_final._prepared(tokenizer, item)


def _generate(
    *,
    model,
    tokenizer,
    item,
    condition,
    entries,
    rules,
    rewrites,
    eos,
    base,
    base_cache,
    cicm_store,
    cicm_original,
    ours_name,
    ours_g,
    full_layers,
    heads,
    s_hi,
):
    if condition == "none":
        ids, reply = s30_final._run_link(
            model, tokenizer, base, base_cache, eos, None, []
        )
        return s30_final._row(item, condition, ids, reply), None
    if condition == "explicit":
        return (
            s30_final._generate_condition(
                model=model,
                tokenizer=tokenizer,
                item=item,
                condition="explicit",
                entries=entries,
                rewrites=rewrites,
                eos=eos,
                base=base,
                base_cache=base_cache,
                drow=None,
                cicm_store=None,
                cicm_original=cicm_original,
                cicm_extended=8,
                full_layers=full_layers,
            ),
            None,
        )
    if condition == "rewrite-auto":
        return (
            s30_final._generate_condition(
                model=model,
                tokenizer=tokenizer,
                item=item,
                condition="rewrite-auto",
                entries=entries,
                rewrites=rewrites,
                eos=eos,
                base=base,
                base_cache=base_cache,
                drow=None,
                cicm_store=None,
                cicm_original=cicm_original,
                cicm_extended=8,
                full_layers=full_layers,
            ),
            None,
        )
    if condition == "M1-r-auto":
        return (
            s30_final._generate_condition(
                model=model,
                tokenizer=tokenizer,
                item=item,
                condition="M1-r-auto",
                entries=entries,
                rewrites=rewrites,
                eos=eos,
                base=base,
                base_cache=base_cache,
                drow=None,
                cicm_store=None,
                cicm_original=cicm_original,
                cicm_extended=8,
                full_layers=full_layers,
            ),
            None,
        )
    if condition == "InstABoost-auto":
        return (
            s30_final._generate_condition(
                model=model,
                tokenizer=tokenizer,
                item=item,
                condition="InstABoost-auto",
                entries=entries,
                rewrites=rewrites,
                eos=eos,
                base=base,
                base_cache=base_cache,
                drow=None,
                cicm_store=None,
                cicm_original=cicm_original,
                cicm_extended=8,
                full_layers=full_layers,
            ),
            None,
        )
    if condition in {"CICM-original-auto", "CICM-extended-auto"}:
        record = {}
        if condition == "CICM-original-auto":
            selected = {
                layer: {
                    int(row["head"])
                    for row in heads
                    if int(row["layer"]) == layer
                }
                for layer in full_layers
            }
            multiplier = cicm_original[1]
            last_only = True
        else:
            selected = {
                layer: set(range(s29_methods.HEADS_PER_LAYER))
                for layer in full_layers
            }
            multiplier = 8
            last_only = False
        bias = s29_methods._cicm_bias(
            prepared=base,
            rules=rules,
            logit_store=cicm_store,
            multiplier=multiplier,
            selected_heads=selected,
            full_layers=full_layers,
        )
        s16.CTX.update(
            sub_record=record,
            probe_links=[s31_version.make_link(rule) for rule in rules],
        )
        try:
            ids, reply = s29_methods._decode_cicm(
                model,
                tokenizer,
                base,
                bias,
                eos,
                base_cache=base_cache,
                last_only=last_only,
            )
        finally:
            s16.CTX.update(sub_record=None, probe_links=None)
        return s30_final._row(item, condition, ids, reply), record
    if condition == "VS-inf-auto":
        ratios = [math.inf for _rule in rules]
    elif condition == "OURS-auto":
        ratios, _plan_g = _ratio_plan(ours_name, rules, entries, s_hi)
    elif condition == "OURS-given":
        given = [_given_rule(base, item)]
        rules = given
        ratios, _plan_g = _ratio_plan(ours_name, rules, entries, s_hi)
    else:
        raise ValueError(f"unknown S31 condition: {condition}")
    links = s31_version.substitution_links(rules, ratios)
    record = {}
    active_g = ours_g if condition in {"OURS-auto", "OURS-given"} else 1
    ids, reply = s31_version.generate_with_version(
        model,
        tokenizer,
        base_cache,
        base,
        links,
        g=active_g,
        max_new=auto.MAX_NEW,
        eos=eos,
        record=record,
    )
    return s30_final._row(item, condition, ids, reply), record


def _attention_summary(record):
    if not record:
        return None
    keys = (
        "old_before",
        "new_before",
        "other_before",
        "old_after",
        "new_after",
        "other_after",
    )
    return {
        key: statistics.fmean(
            value for layer in record.values() for value in layer.get(key, [])
        )
        for key in keys
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--expected-items", type=int, default=0)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--cicm-grid", type=Path, required=True)
    parser.add_argument("--head-selection", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
