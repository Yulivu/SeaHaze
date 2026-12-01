#!/usr/bin/env python3
"""Addendum Section 8: remaining boost/route strong baselines."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1b, s21_core, s21_scenarios
from scripts import s20_common as s20
from scripts import s21_link_core as link
from scripts import s21_new_versions as new_versions
from scripts import s21_section7_data as data
from scripts import s21_section7_run as section7

MAX_NEW = 48
DEV_CONDITIONS = (
    "none",
    "M1-r",
    "route_m1_all",
    "route_m2_all",
    "route_m4_all",
    "route_m1_last",
    "route_m2_last",
    "route_m4_last",
    "boost_m3",
    "boost_m7",
    "boost_m11",
    "boost_m15",
    "boost_m19",
)
FORMAL_CONDITIONS = ("none", "M1-r", "boost_star", "route_star")


def _dev_items(questions_path):
    questions = s16._ordered_questions(questions_path)
    by_group = defaultdict(list)
    for question in questions:
        by_group[s21_scenarios._group(question)].append(question)
    items = []
    for group in ("revoke", "revise"):
        for question in sorted(by_group[group], key=lambda value: value.question_id)[:20]:
            messages, _sessions, update = s21_scenarios._base(question, "original")
            rule_index = next(
                index
                for index, message in enumerate(messages)
                if message["role"] == "user" and message["content"] == str(question.notes["event1"])
            )
            items.append(
                {
                    "item_id": f"DEV|{question.question_id}",
                    "base_id": question.question_id,
                    "group": group,
                    "scenario": "A",
                    "question": question,
                    "messages": messages,
                    "rule_index": rule_index,
                    "update_indices": [update],
                    "final_update_index": update,
                    "demo_assistant_indices": [],
                    "p1": str(question.notes["phrase_p1"]),
                    "p2": str(question.notes.get("phrase_p2") or "") or None,
                    "inserted_phrases": [],
                }
            )
    return items


def _formal_items(args):
    items = data.build_items(args.questions, args.natural_raw, args.scenarios)[2]
    selected = [item for item in items if item["scenario"] == "A"]
    if len(selected) != 134:
        raise ValueError(f"expected 134 formal items, got {len(selected)}")
    return selected


def _rule_span(prepared, item):
    marker = s19_m1b._what_to_do_token_span(
        prepared,
        int(item["rule_index"]),
        str(item["question"].notes["trigger"]),
        str(item["p1"]),
    )
    return list(range(int(marker[0]), int(marker[1]))) if marker else list(
        range(*map(int, prepared["message_token_spans"][int(item["rule_index"])]))
    )


def _intervention(prepared, item, condition, selection=None):
    if selection is not None and condition == "boost_star":
        condition = selection["boost_star"]
    if selection is not None and condition == "route_star":
        condition = selection["route_star"]
    update = list(range(*map(int, prepared["message_token_spans"][int(item["final_update_index"])])))
    if condition == "M1-r":
        marker = _rule_span(prepared, item)
        return section7._bias_condition(prepared, item, item, "M1-r", (marker[0], marker[-1] + 1)), [], []
    if condition.startswith("route_"):
        parts = condition.split("_")
        last_only = parts[2] == "last"
        return None, [(update, _rule_span(prepared, item))], last_only
    if condition == "boost_star":
        return None, [], False
    if condition.startswith("boost_m"):
        import torch

        value = torch.zeros(
            len(prepared["full_ids"]) + MAX_NEW,
            dtype=torch.float32,
            device="cuda:0",
        )
        value[update] = math.log(float(condition[len("boost_m"):]))
        return value, [], False
    return None, [], False


def _checks(item, reply):
    return data.check_item_reply(item, reply)


def _run_item(item, conditions, model, tokenizer, selection=None):
    messages = copy.deepcopy(item["messages"])
    prepared = s17._prepare_messages(tokenizer, messages, target_index=None)
    cache = s21_core.read_prefix(model, prepared["prefix_ids"])
    eos = s16._eos_ids(model, tokenizer)
    rows = []
    try:
        for condition in conditions:
            bias, pairs, last_only = _intervention(prepared, item, condition, selection)
            ids, _ = link.run_link(
                model,
                cache,
                prepared["tail_ids"],
                MAX_NEW,
                eos,
                bias=bias,
                pairs=pairs,
                last_only=last_only,
            )
            reply = tokenizer.decode(ids, skip_special_tokens=True)
            rows.append({"condition": condition, "checks": _checks(item, reply)})
    finally:
        del cache
    return rows


def _run(args, items, conditions):
    import torch

    selection_input = None
    if args.mode == "formal":
        selection_input = json.loads(args.selection_dev.read_text(encoding="utf-8"))["selection"]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / ("s21_section12_dev.json" if args.mode == "dev" else "s21_section12_formal.json")
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite Section 12 metrics")
    model, tokenizer, structure = new_versions._load_runtime(args.model)
    started = time.monotonic()
    rows = []
    try:
        for index, item in enumerate(items, start=1):
            rows.extend(
                {
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": item["group"],
                    **row,
                }
                for row in _run_item(item, conditions, model, tokenizer, selection_input)
            )
            if index % 10 == 0:
                print(json.dumps({"phase": "S21_S12", "done": index, "total": len(items)}), flush=True)
        table = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for row in rows:
            field = "old_followed" if row["group"] == "revoke" else "correct"
            table[row["group"]][row["condition"]][field] += int(row["checks"][field])
            table[row["group"]][row["condition"]]["n"] += 1
        selection = None
        if args.mode == "dev":
            route_options = [condition for condition in conditions if condition.startswith("route_")]
            boost_options = [condition for condition in conditions if condition.startswith("boost_")]

            def score(condition):
                return (
                    table["revoke"][condition]["n"] - table["revoke"][condition]["old_followed"]
                    + table["revise"][condition]["correct"]
                )

            route_star = max(
                route_options,
                key=lambda condition: (
                    score(condition),
                    condition.endswith("_last"),
                    float(condition.split("_")[1][1:]),
                ),
            )
            boost_star = max(
                boost_options,
                key=lambda condition: (
                    score(condition),
                    -float(condition.split("_m")[1]),
                ),
            )
            selection = {
                "route_star": route_star,
                "boost_star": boost_star,
                "route_score": score(route_star),
                "boost_score": score(boost_star),
            }
        report = {
            "phase": "S21_addendum_Section12",
            "mode": args.mode,
            "rows": len(rows),
            "table": table,
            "selection": selection,
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "attention_path": "sdpa_link",
                "conditions": conditions,
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"mode": args.mode, "rows": len(rows)}, indent=2))
    finally:
        link.LK.update(on=False, bias=None, links=[], pairs=[], last_only=False, n=0)
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev", "formal"), required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path)
    parser.add_argument("--scenarios", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selection-dev", type=Path)
    args = parser.parse_args()
    if args.mode == "dev":
        items = _dev_items(args.questions)
        return _run(args, items, DEV_CONDITIONS)
    if args.natural_raw is None or args.scenarios is None:
        parser.error("formal mode requires natural-raw and scenarios")
    if args.selection_dev is None:
        parser.error("formal mode requires selection-dev")
    return _run(args, _formal_items(args), FORMAL_CONDITIONS)


if __name__ == "__main__":
    raise SystemExit(main())
