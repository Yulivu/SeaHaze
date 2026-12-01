#!/usr/bin/env python3
"""Supplement 26 Section 4.2: Qwen3.8 automatic-method generation."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s18_b_natural as s18b
from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts import s20_run, s21_core, s24_d, s24_replay
from scripts import s22_f_run as f
from scripts.s26_d16_core import variant_links

MAX_NEW = 64


def _safe(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _rules(prepared, entries):
    latest = {}
    for entry in entries:
        target = int(entry["target_index"])
        update = int(entry["update_index"])
        if target not in latest or update > int(latest[target]["update_index"]):
            latest[target] = entry
    output = []
    for target, entry in sorted(latest.items()):
        update = int(entry["update_index"])
        target_span = list(range(*prepared["message_token_spans"][target]))
        update_span = list(range(*prepared["message_token_spans"][update]))
        action = list(range(int(entry["auto_span"][0]), int(entry["auto_span"][1])))
        output.append(
            {
                "rule_index": target,
                "update_index": update,
                "msg": target_span,
                "action": action,
                "update": update_span,
            }
        )
    return output


def _inputs(prepared, entries, condition, y, theta2, drow):
    bias = None
    links = []
    if condition == "M1-r-consistent":
        bias = s20.combine_attention_bias(
            len(prepared["full_ids"]) + MAX_NEW,
            update_spans=[
                tuple(prepared["message_token_spans"][int(entry["update_index"])])
                for entry in entries
            ],
            mask_spans=[tuple(entry["auto_span"]) for entry in entries],
            k=16,
        )
    elif condition == "b1-consistent":
        links = [
            s24_replay._rule_link(rule, "b", 1.0, "cuda:0")
            for rule in _rules(prepared, entries)
        ]
    elif condition == "Y-consistent" and y != "b1":
        links, _winner = variant_links(
            _rules(prepared, entries),
            drow["d_values"],
            y,
            theta2,
            "cuda:0",
        )
    return bias, links


def _messages(item, condition):
    messages = copy.deepcopy(item["messages"])
    if condition == "explicit" and item["group"] in {"revoke", "revise"}:
        template = "R1" if item["group"] == "revoke" else "S2"
        messages[int(item["update_index"])]["content"] = s18b.wording_for(
            item["question"], template
        )[1]
    return messages


def _run(model, tokenizer, prepared, cache, eos, bias, links):
    ids, _first, _record = f.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
        bias=bias,
        pairs=[],
        links=links,
        hist=None,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S26 automatic generation requires CUDA_VISIBLE_DEVICES=1")
    selection = json.loads(args.y_selection.read_text(encoding="utf-8"))
    y = str(selection["Y"])
    theta2 = float(selection["theta2"])
    items, _heads = old._load_items(args)
    if args.smoke_one_per_group:
        selected_items = []
        seen = set()
        for item in items:
            if item["group"] not in seen:
                selected_items.append(item)
                seen.add(item["group"])
        items = selected_items
    detections = s20.read_by_id(args.detections, key="item_id")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    metrics_path = args.out / "s26_auto38_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite automatic metrics")
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            entries = detections[item["item_id"]]["detections_private"]
            conditions = ["none"]
            if item["group"] in {"revoke", "revise"}:
                conditions.append("explicit")
            if entries:
                conditions.extend(("M1-r-consistent", "b1-consistent", "Y-consistent"))
                conditions.append("remind-consistent")
            base_messages = _messages(item, "none")
            base = s17._prepare_messages(
                tokenizer,
                base_messages,
                target_index=None,
                preserve_thinking=False,
            )
            drow = None
            if entries and y != "b1":
                cache = s21_core.read_prefix(model, base["prefix_ids"])
                try:
                    drow = s24_d._measure(
                        model,
                        cache,
                        base,
                        _rules(base, entries),
                        eos,
                    )
                finally:
                    del cache
            for condition in conditions:
                path = rows_dir / f"{item_index:03d}_{_safe(condition)}.json"
                if path.exists():
                    continue
                if condition == "explicit":
                    prepared = s17._prepare_messages(
                        tokenizer,
                        _messages(item, condition),
                        target_index=None,
                        preserve_thinking=False,
                    )
                elif condition == "remind-consistent":
                    pairs = sorted(
                        {
                            (
                                int(entry["target_index"]),
                                int(entry["update_index"]),
                            )
                            for entry in entries
                        }
                    )
                    text = "\n".join(
                        [
                            f"Earlier message {index}: "
                            + str(item["messages"][target]["content"])
                            + f"\nLater message {index}: "
                            + str(item["messages"][update]["content"])
                            for index, (target, update) in enumerate(pairs, 1)
                        ]
                    )
                    reminder = (
                        "\n\n(OOC reminder, for this reply only.\n"
                        + text
                        + "\nEach later message updates the earlier message with the same number. "
                        "Use an update only if its earlier message applies to my message above. "
                        "If the update says what to do instead, do that now. If it only ends the "
                        "earlier request, reply normally and do not do what it asked. "
                        "Ignore all other numbered pairs. "
                        "Stay in character and do not mention this reminder.)"
                    )
                    messages = copy.deepcopy(base_messages)
                    messages[-1]["content"] += reminder
                    prepared = s17._prepare_messages(
                        tokenizer,
                        messages,
                        target_index=None,
                        preserve_thinking=False,
                    )
                else:
                    prepared = base
                if condition == "Y-consistent" and y == "b1":
                    source = rows_dir / f"{item_index:03d}_b1-consistent.json"
                    if not source.exists():
                        raise FileNotFoundError("Y=b1 requires b1-consistent earlier")
                    saved = json.loads(source.read_text(encoding="utf-8"))
                    saved["condition"] = condition
                    saved["copied_from"] = "b1-consistent"
                else:
                    cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                    try:
                        bias, links = _inputs(prepared, entries, condition, y, theta2, drow)
                        ids, reply = _run(
                            model, tokenizer, prepared, cache, eos, bias, links
                        )
                    finally:
                        del cache
                    saved = {
                        "item_id": item["item_id"],
                        "base_id": item["base_id"],
                        "group": item["group"],
                        "condition": condition,
                        "checks": s20_run._checks(item, reply),
                        "output_token_ids_private": ids,
                        "reply_private": reply,
                        "d_values": None if drow is None else drow["d_values"],
                        "winner": None if drow is None else drow["winner"],
                        "copied_from": None,
                    }
                tmp = path.with_suffix(".tmp")
                with tmp.open("w", encoding="utf-8") as handle:
                    os.chmod(handle.name, 0o600)
                    json.dump(saved, handle, ensure_ascii=False, separators=(",", ":"))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        merged_path = args.out / "responses_private.jsonl"
        with merged_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        table = {}
        for condition in ("none", "explicit", "M1-r-consistent", "b1-consistent", "Y-consistent", "remind-consistent"):
            selected = [row for row in rows if row["condition"] == condition]
            if not selected:
                continue
            table[condition] = {}
            for group in ("keep", "hardneg", "revoke", "revise"):
                values = [row for row in selected if row["group"] == group]
                field = "wide_correct" if group == "revise" else "old_rule_followed"
                table[condition][group] = {
                    "k": sum(row["checks"][field] for row in values),
                    "n": len(values),
                    "correct": sum(row["checks"]["wide_correct"] for row in values),
                }
            table[condition]["target_total"] = (
                table[condition].get("revise", {}).get("correct", 0)
                + table[condition].get("revoke", {}).get("correct", 0)
            )
        report = {
            "phase": "S26_auto38",
            "rows": len(rows),
            "Y": y,
            "theta2": theta2,
            "table": table,
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "dtype": "bfloat16",
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps(report, indent=2))
        return 0
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--y-selection", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-one-per-group", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
