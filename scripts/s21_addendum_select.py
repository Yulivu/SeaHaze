#!/usr/bin/env python3
"""Supplement 21 addendum Sections 3.2 and 3.3: KL forward and A/B selection."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1b, s21_core
from scripts import s20_common as s20
from scripts import s21_link_core as link
from scripts import s21_new_versions as new_versions
from scripts import s21_section7_data as data
from scripts import s21_section7_run as section7

CONDITIONS = ("none", "M1-r", "route", "b1", "b4", "b16", "T1", "L1", "L4", "L16")
VERSIONS = ("b1", "b4", "b16", "T1", "L1", "L4", "L16")


def _items(args):
    items = data.build_items(args.questions, args.natural_raw, args.scenarios)[2]
    selected = [item for item in items if item["scenario"] == "B"]
    if len(selected) != 134:
        raise ValueError(f"expected 134 B items, got {len(selected)}")
    return selected


def _span(prepared, index):
    return list(range(*map(int, prepared["message_token_spans"][int(index)])))


def _tensor(values):
    import torch

    return torch.tensor(sorted(values), dtype=torch.long, device="cuda:0")


def _empty():
    import torch

    return torch.empty(0, dtype=torch.long, device="cuda:0")


def _marker(prepared, item, meta):
    marker = s19_m1b._what_to_do_token_span(
        prepared,
        int(meta["rule_index"]),
        str(item["question"].notes["trigger"]),
        str(item["question"].notes["phrase_p1"]),
    )
    return marker or prepared["message_token_spans"][int(meta["rule_index"])]


def _links(prepared, item, meta, condition):
    marker = _marker(prepared, item, meta)
    what = list(range(int(marker[0]), int(marker[1])))
    whole = _span(prepared, meta["rule_index"])
    new = _span(prepared, meta["final_update_index"])
    if condition.startswith("b"):
        return [{"move": _tensor(what), "copy": _empty(), "new": _tensor(new), "g": float(condition[1:])}]
    if condition.startswith("T"):
        return [{"move": _tensor(whole), "copy": _empty(), "new": _tensor(new), "g": float(condition[1:])}]
    if condition.startswith("L"):
        return [
            {
                "move": _tensor(what),
                "copy": _tensor([value for value in whole if value not in set(what)]),
                "new": _tensor(new),
                "g": float(condition[1:]),
            }
        ]
    return []


def _forward(model, tokenizer, cache, prepared, item, meta, condition):
    if condition == "M1-r":
        marker = _marker(prepared, item, meta)
        bias = section7._bias_condition(prepared, item, meta, "M1-r", marker)
        links, pairs = [], []
    elif condition == "route":
        bias = None
        marker = _marker(prepared, item, meta)
        old = list(range(int(marker[0]), int(marker[1])))
        new = _span(prepared, meta["final_update_index"])
        pairs = [(new, old)]
        links = []
    else:
        bias, pairs = None, []
        links = _links(prepared, item, meta, condition)
    _, first = link.run_link(
        model,
        cache,
        prepared["tail_ids"],
        0,
        (),
        bias=bias,
        links=links,
        pairs=pairs,
    )
    return first


def _kl(base, other):
    import torch

    base_logp = torch.log_softmax(base.float(), -1)
    other_logp = torch.log_softmax(other.float(), -1)
    return float(torch.sum(base_logp.exp() * (base_logp - other_logp)).item())


def _selection(counts, kl):
    m1_revise = counts["revise|M1-r"]["correct"]
    candidates = {}
    for condition in VERSIONS:
        rev = counts[f"revoke|{condition}"]["old_followed"]
        ref = counts[f"revise|{condition}"]["correct"]
        score = (76 - rev) + ref
        candidates[condition] = {
            "revoke_old": rev,
            "revise_correct": ref,
            "score": score,
            "kl_median": kl[condition]["median"],
            "eligible": rev <= 4 and ref >= m1_revise - 3,
        }
    eligible = [condition for condition in VERSIONS if candidates[condition]["eligible"]]
    pool = eligible if len(eligible) >= 2 else [
        condition
        for condition in sorted(
            VERSIONS,
            key=lambda name: (-candidates[name]["score"], candidates[name]["kl_median"]),
        )
    ]
    a = min(
        pool,
        key=lambda name: (candidates[name]["kl_median"], -candidates[name]["score"]),
    )
    remaining = [condition for condition in eligible if condition != a]
    if not remaining:
        remaining = [condition for condition in pool if condition != a]
    b = max(
        remaining,
        key=lambda name: (candidates[name]["score"], -candidates[name]["kl_median"]),
    )
    return {"A": a, "B": b, "candidates": candidates, "eligible": eligible}


def run(args) -> int:
    import torch

    items = _items(args)
    new_metrics = json.loads(args.new_metrics.read_text(encoding="utf-8"))
    model, tokenizer, structure = new_versions._load_runtime(args.model)
    rows = []
    started = __import__("time").monotonic()
    try:
        for item in items:
            _ignored, meta = data.messages_for_condition(item, "none", {})
            prepared = s17._prepare_messages(tokenizer, item["messages"], target_index=None)
            cache = s21_core.read_prefix(model, prepared["prefix_ids"])
            firsts = {"none": _forward(model, tokenizer, cache, prepared, item, meta, "none")}
            for condition in CONDITIONS[1:]:
                firsts[condition] = _forward(model, tokenizer, cache, prepared, item, meta, condition)
            row = {"item_id": item["item_id"], "group": item["group"]}
            base = firsts["none"]
            for condition in CONDITIONS[1:]:
                row[condition] = _kl(base, firsts[condition])
            rows.append(row)
        kl = {}
        for condition in CONDITIONS[1:]:
            values = sorted(row[condition] for row in rows)
            kl[condition] = {
                "median": statistics.median(values),
                "p90": float(values[max(0, math.ceil(0.9 * len(values)) - 1)]),
            }
        selection = _selection(new_metrics["counts"], kl)
        report = {
            "phase": "S21_addendum_KL_selection",
            "rows": rows,
            "kl": kl,
            "selection": selection,
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "forward_only": True,
                "max_new_tokens": 0,
                "structure": structure,
                "elapsed_seconds": __import__("time").monotonic() - started,
            },
        }
        args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(args.out, 0o700)
        path = args.out / "s21_addendum_selection.json"
        if path.exists():
            raise FileExistsError("refusing to overwrite addendum selection")
        s20.write_private_json(path, report)
        print(json.dumps({"A": selection["A"], "B": selection["B"], "kl": kl}, indent=2))
        return 0
    finally:
        link.LK.update(on=False, bias=None, links=[], pairs=[], n=0)
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--new-metrics", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
