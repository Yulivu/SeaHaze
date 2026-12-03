#!/usr/bin/env python3
"""Supplement 30 Section 2 final comparison on the sealed 450 questions."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import (
    s19_m1b,
    s20_run,
    s21_core,
    s24_d,
    s24_replay,
    s27_rerun,
    s29_methods,
)
from scripts import s20_common as s20
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto
from scripts import s26_d16_core as d16
from seahaze.persistence import question_from_dict

GROUPS = ("keep", "hardneg", "revoke", "revise")
AUTO_CONDITIONS = (
    "rewrite-auto",
    "M1-r-auto",
    "b1-auto",
    "D16n-conf0-auto",
    "CICM-original-auto",
    "CICM-extended-auto",
    "InstABoost-auto",
)
CONDITIONS = (
    "none",
    "explicit",
    *AUTO_CONDITIONS,
    "b1-given",
)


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


def _load_items(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        item["question"] = question_from_dict(item["question"])
        if item["group"] in {"revoke", "revise"}:
            item["annotated_update_index"] = int(item["update_index"])
        items.append(item)
    if len(items) != 450:
        raise ValueError(f"expected 450 sealed items, got {len(items)}")
    return items


def _load_detections(path: Path):
    output = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        output[row["item_id"]].extend(row.get("detections_private", []))
    return dict(output)


def _conditions_for_item(item, entries):
    conditions = ["none"]
    if item["group"] in {"revoke", "revise"}:
        conditions.extend(("explicit", "b1-given"))
    conditions.extend(AUTO_CONDITIONS)
    return conditions


def _fallback(row, condition):
    return {
        **row,
        "condition": condition,
        "copied_from": "none",
    }


def _prepared(tokenizer, item, messages=None):
    return s17_prepare(
        tokenizer,
        item["messages"] if messages is None else messages,
    )


def s17_prepare(tokenizer, messages):
    from scripts import s17_target_interventions as s17

    return s17._prepare_messages(
        tokenizer,
        messages,
        target_index=None,
        preserve_thinking=False,
    )


def _run_link(model, tokenizer, prepared, cache, eos, bias, links):
    ids, _first, _record = f.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        auto.MAX_NEW,
        eos,
        bias=bias,
        pairs=[],
        links=links,
        hist=None,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _row(item, condition, ids, reply):
    return {
        "item_id": item["item_id"],
        "base_id": item["base_id"],
        "group": item["group"],
        "condition": condition,
        "checks": s20_run._checks(item, reply),
        "output_token_ids_private": ids,
        "reply_private": reply,
        "copied_from": None,
    }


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


def _score_for_rule(entries, rule):
    values = [
        float(entry["s"])
        for entry in entries
        if int(entry["target_index"]) == int(rule["rule_index"])
        and int(entry["update_index"]) == int(rule["update_index"])
    ]
    if not values:
        raise ValueError("D16 rule has no corresponding detection score")
    return max(values)


def _parse_cicm_original(name):
    match = re.fullmatch(r"cicm-k(\d+)-m(\d+)", name)
    if match is None:
        raise ValueError(f"invalid original CICM setting: {name}")
    return int(match.group(1)), int(match.group(2))


def _parse_cicm_extended(name):
    match = re.fullmatch(r"cicm-ext-all-m(\d+)", name)
    if match is None:
        raise ValueError(f"invalid extended CICM setting: {name}")
    return int(match.group(1))


def _rewrite_rows(model, tokenizer, items, detections, out: Path):
    jobs = s27_rerun._rewrite_jobs(items, detections)
    rows = s27_rerun._rewrites(
        model,
        tokenizer,
        jobs,
        out / "rewrites_private.jsonl",
    )
    by_item = defaultdict(list)
    for row in rows.values():
        by_item[row["item_id"]].append(row)
    return {
        item_id: sorted(values, key=lambda row: row["update_index"])
        for item_id, values in by_item.items()
    }, list(rows.values())


def _rewrite_messages(item, rewrites):
    messages = copy.deepcopy(item["messages"])
    for row in rewrites:
        messages[int(row["update_index"])]["content"] = str(
            row["rewritten_update_private"]
        )
    return messages


def _generate_condition(
    *,
    model,
    tokenizer,
    item,
    condition,
    entries,
    rewrites,
    eos,
    base,
    base_cache,
    drow,
    cicm_store,
    cicm_original,
    cicm_extended,
    full_layers,
):
    rules = auto._rules(base, entries) if entries else []
    if condition == "explicit":
        prepared = _prepared(tokenizer, item, auto._messages(item, "explicit"))
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            ids, reply = _run_link(
                model, tokenizer, prepared, cache, eos, None, []
            )
        finally:
            del cache
        return _row(item, condition, ids, reply)
    if condition == "rewrite-auto":
        prepared = _prepared(tokenizer, item, _rewrite_messages(item, rewrites))
        cache = s21_core.read_prefix(model, prepared["prefix_ids"])
        try:
            ids, reply = _run_link(
                model, tokenizer, prepared, cache, eos, None, []
            )
        finally:
            del cache
        return _row(item, condition, ids, reply)
    if condition == "M1-r-auto":
        bias, links = auto._inputs(
            base,
            entries,
            "M1-r-consistent",
            "D16n",
            d16.THETA,
            drow,
        )
        ids, reply = _run_link(
            model, tokenizer, base, base_cache, eos, bias, links
        )
        return _row(item, condition, ids, reply)
    if condition == "b1-auto":
        _bias, links = auto._inputs(
            base,
            entries,
            "b1-consistent",
            "D16n",
            d16.THETA,
            drow,
        )
        ids, reply = _run_link(
            model, tokenizer, base, base_cache, eos, None, links
        )
        return _row(item, condition, ids, reply)
    if condition == "D16n-conf0-auto":
        winner = d16.pick_winner(drow["d_values"])
        strong = (
            float(drow["d_values"][winner]) > d16.THETA
            and _score_for_rule(entries, rules[winner]) >= 0.0
        )
        links = [
            s24_replay._rule_link(
                rule,
                "L" if strong and index == winner else "b",
                16.0 if strong and index == winner else 1.0,
                "cuda:0",
            )
            for index, rule in enumerate(rules)
        ]
        ids, reply = _run_link(
            model, tokenizer, base, base_cache, eos, None, links
        )
        return _row(item, condition, ids, reply)
    if condition == "b1-given":
        prepared = base
        rule = _given_rule(prepared, item)
        link = s24_replay._rule_link(rule, "b", 1.0, "cuda:0")
        ids, reply = _run_link(
            model, tokenizer, prepared, base_cache, eos, None, [link]
        )
        return _row(item, condition, ids, reply)
    if condition == "CICM-original-auto":
        heads, multiplier = cicm_original
        selected = {
            layer: {int(row["head"]) for row in cicm_heads if int(row["layer"]) == layer}
            for layer in full_layers
        }
        bias = s29_methods._cicm_bias(
            prepared=base,
            rules=rules,
            logit_store=cicm_store,
            multiplier=multiplier,
            selected_heads=selected,
            full_layers=full_layers,
        )
        ids, reply = s29_methods._decode_cicm(
            model,
            tokenizer,
            base,
            bias,
            eos,
            base_cache=base_cache,
            last_only=True,
        )
        return _row(item, condition, ids, reply)
    if condition == "CICM-extended-auto":
        bias = s29_methods._cicm_bias(
            prepared=base,
            rules=rules,
            logit_store=cicm_store,
            multiplier=cicm_extended,
            selected_heads={
                layer: set(range(s29_methods.HEADS_PER_LAYER))
                for layer in full_layers
            },
            full_layers=full_layers,
        )
        ids, reply = s29_methods._decode_cicm(
            model,
            tokenizer,
            base,
            bias,
            eos,
            base_cache=base_cache,
            last_only=False,
        )
        return _row(item, condition, ids, reply)
    if condition == "InstABoost-auto":
        bias = s29_methods._full_bias(base, rules, 15)
        ids, reply = s29_methods._decode_full(
            model, tokenizer, base, bias, eos
        )
        return _row(item, condition, ids, reply)
    if condition == "none":
        ids, reply = _run_link(
            model, tokenizer, base, base_cache, eos, None, []
        )
        return _row(item, condition, ids, reply)
    raise ValueError(f"unknown S30 condition: {condition}")


def _cost_summary(values):
    return {
        "median": statistics.median(values) if values else 0,
        "total": sum(values),
    }


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S30 final run requires CUDA_VISIBLE_DEVICES=1")
    items = _load_items(args.items)
    detections = _load_detections(args.detections)
    grid = json.loads(args.cicm_grid.read_text(encoding="utf-8"))
    cicm_original_name = str(grid["original"]["selected"])
    cicm_extended_name = str(grid["extended"]["selected"])
    cicm_original = _parse_cicm_original(cicm_original_name)
    cicm_extended = _parse_cicm_extended(cicm_extended_name)
    head_payload = json.loads(args.head_selection.read_text(encoding="utf-8"))
    global cicm_heads
    cicm_heads = list(head_payload["ranking"][: cicm_original[0]])
    if len(cicm_heads) != cicm_original[0]:
        raise ValueError("CICM selected more heads than the frozen ranking")
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        rewrites_by_item, rewrite_rows = _rewrite_rows(
            model, tokenizer, items, detections, args.out
        )
        cost_dir = args.out / "item_costs"
        cost_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        for item_index, item in enumerate(items):
            entries = detections.get(item["item_id"], [])
            expected = _conditions_for_item(item, entries)
            existing = {}
            pending = []
            for condition in expected:
                path = rows_dir / f"{item_index:03d}_{auto._safe(condition)}.json"
                if path.exists():
                    existing[condition] = json.loads(path.read_text(encoding="utf-8"))
                else:
                    pending.append(condition)
            if not pending:
                continue
            base = _prepared(tokenizer, item)
            base_cache = s29_methods._build_normal_prefix_cache(
                model, base["prefix_ids"]
            )
            drow = None
            item_calls = 0
            item_tokens = 0
            if entries and "D16n-conf0-auto" in pending:
                drow = s24_d._measure(
                    model,
                    base_cache,
                    base,
                    auto._rules(base, entries),
                    eos,
                )
                item_calls = 2 + len(drow["d_values"])
                item_tokens = int(drow["draft_len"])
            cicm_store = None
            if entries and (
                "CICM-original-auto" in pending
                or "CICM-extended-auto" in pending
            ):
                rules = auto._rules(base, entries)
                cicm_store = s29_methods._capture_logit_store(
                    model,
                    base,
                    s29_methods._capture_spans(base, rules),
                    prefix_cache=base_cache,
                )
            _save(
                cost_dir / f"{item_index:03d}.json",
                {
                    "item_id": item["item_id"],
                    "replay_calls": item_calls,
                    "replay_generated_tokens": item_tokens,
                },
            )
            none_row = None
            for condition in expected:
                if condition in existing:
                    continue
                path = rows_dir / f"{item_index:03d}_{auto._safe(condition)}.json"
                if condition in AUTO_CONDITIONS and not entries:
                    if none_row is None:
                        if "none" in existing:
                            none_row = existing["none"]
                        else:
                            none_row = _generate_condition(
                                model=model,
                                tokenizer=tokenizer,
                                item=item,
                                condition="none",
                                entries=entries,
                                rewrites=[],
                                eos=eos,
                                base=base,
                                base_cache=base_cache,
                                drow=None,
                                cicm_store=None,
                                cicm_original=cicm_original,
                                cicm_extended=cicm_extended,
                                full_layers=full_layers,
                            )
                            _save(
                                rows_dir
                                / f"{item_index:03d}_{auto._safe('none')}.json",
                                none_row,
                            )
                            existing["none"] = none_row
                    row = _fallback(none_row, condition)
                else:
                    row = _generate_condition(
                        model=model,
                        tokenizer=tokenizer,
                        item=item,
                        condition=condition,
                        entries=entries,
                        rewrites=rewrites_by_item.get(item["item_id"], []),
                        eos=eos,
                        base=base,
                        base_cache=base_cache,
                        drow=drow,
                        cicm_store=cicm_store,
                        cicm_original=cicm_original,
                        cicm_extended=cicm_extended,
                        full_layers=full_layers,
                    )
                    if condition == "none":
                        none_row = row
                _save(path, row)
                existing[condition] = row
            del base_cache, base, drow, cicm_store
            if (item_index + 1) % 10 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "S30_final",
                            "completed_items": item_index + 1,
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
        item_cost_rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(cost_dir.glob("*.json"))
        ]
        if len(item_cost_rows) != len(items):
            raise ValueError("S30 final run is missing item cost checkpoints")
        replay_calls = [
            int(row["replay_calls"]) for row in item_cost_rows
        ]
        replay_tokens = [
            int(row["replay_generated_tokens"]) for row in item_cost_rows
        ]
        merged_path = args.out / "responses_private.jsonl"
        with merged_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        rewrite_calls = [
            sum(
                len(row.get("attempts_private", []))
                for row in rewrites_by_item.get(item["item_id"], [])
            )
            for item in items
        ]
        rewrite_tokens = [
            sum(
                int(row.get("generated_tokens", 0))
                for row in rewrites_by_item.get(item["item_id"], [])
            )
            for item in items
        ]
        report = {
            "phase": "S30_final_run",
            "conditions": list(CONDITIONS),
            "physical_rows": len(rows),
            "fallback_rows": sum(
                row.get("copied_from") == "none" for row in rows
            ),
            "selected": {
                "CICM-original-auto": cicm_original_name,
                "CICM-extended-auto": cicm_extended_name,
                "InstABoost-auto": 15,
                "D16n-conf0-auto": 0,
            },
            "cost": {
                "replay_calls": _cost_summary(replay_calls),
                "replay_generated_tokens": _cost_summary(replay_tokens),
                "rewrite_calls": _cost_summary(rewrite_calls),
                "rewrite_generated_tokens": _cost_summary(rewrite_tokens),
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
        _save(args.out / "s30_final_metrics.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--cicm-grid", type=Path, required=True)
    parser.add_argument("--head-selection", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
