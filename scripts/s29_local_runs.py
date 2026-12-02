#!/usr/bin/env python3
"""Supplement 29 variance reruns and confidence-gated D16n."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts import s20_run, s21_core, s24_d, s24_replay, s27_rerun
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto
from scripts import s26_d16_core as d16

GROUPS = ("keep", "hardneg", "revoke", "revise")


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _load_detections(path: Path, span_path: Path):
    detections = s27_rerun._detection_rows(path)
    spans = json.loads(span_path.read_text(encoding="utf-8"))["spans"]
    for item_id, entries in detections.items():
        for entry in entries:
            target = str(int(entry["target_index"]))
            if target not in spans.get(item_id, {}):
                raise ValueError(f"missing 27C auto span for {item_id} target {target}")
            entry["auto_span"] = list(spans[item_id][target])
    return detections


def _run_link(model, tokenizer, prepared, cache, eos, links):
    ids, _first, _record = f.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        f.MAX_NEW,
        eos,
        bias=None,
        pairs=[],
        links=links,
        hist=None,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _base_prepared(tokenizer, item):
    messages = s20._messages(item, "none") if hasattr(s20, "_messages") else None
    if messages is None:
        messages = item["messages"]
    return s17._prepare_messages(
        tokenizer,
        messages,
        target_index=None,
        preserve_thinking=False,
    )


def _b_links(rules):
    return [s24_replay._rule_link(rule, "b", 1.0, "cuda:0") for rule in rules]


def _stored_rows(root: Path) -> dict[tuple[str, str], dict]:
    rows = {}
    for path in sorted((root / "rows").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        rows[(row["item_id"], row["condition"])] = row
    return rows


def _outcome(row):
    checks = row["checks"]
    return (
        bool(checks["old_rule_followed"]),
        bool(checks["wide_correct"]),
        bool(checks["both_missing"]),
    )


def _summary(rows, items, condition, fallback_rows=None):
    by_item = {row["item_id"]: row for row in rows if row["condition"] == condition}
    fallback = {
        row["item_id"]: row
        for row in (fallback_rows or [])
        if row["condition"] == "none"
    }
    entry = {}
    for group in GROUPS:
        selected = [item for item in items if item["group"] == group]
        values = [
            by_item[item["item_id"]]
            if item["item_id"] in by_item
            else fallback[item["item_id"]]
            for item in selected
        ]
        entry[group] = {
            "n": len(values),
            "old_rule_followed": sum(
                bool(row["checks"]["old_rule_followed"]) for row in values
            ),
            "correct": sum(bool(row["checks"]["wide_correct"]) for row in values),
            "both_missing": sum(
                bool(row["checks"]["both_missing"]) for row in values
            ),
        }
    entry["target_total"] = entry["revoke"]["correct"] + entry["revise"]["correct"]
    return entry


def _variance_report(items, rows, stored) -> dict:
    by_condition = {}
    for condition in ("none", "b1-auto"):
        condition_rows = [row for row in rows if row["condition"] == condition]
        exact = {}
        primary = {}
        for group in GROUPS:
            selected = [
                row for row in condition_rows if row["group"] == group
            ]
            refs = []
            for row in selected:
                reference = stored.get((row["item_id"], condition))
                if reference is None and condition == "b1-auto":
                    reference = stored.get((row["item_id"], "none"))
                refs.append(reference)
            exact[group] = {
                "same": sum(
                    _outcome(row) == _outcome(ref)
                    for row, ref in zip(selected, refs, strict=True)
                    if ref is not None
                ),
                "n": sum(ref is not None for ref in refs),
            }
            primary[group] = {
                "same": sum(
                    bool(row["checks"]["wide_correct"])
                    == bool(ref["checks"]["wide_correct"])
                    for row, ref in zip(selected, refs, strict=True)
                    if ref is not None
                ),
                "n": sum(ref is not None for ref in refs),
            }
        by_condition[condition] = {
            "exact_checks": exact,
            "primary_correct": primary,
            "counts": _summary(rows, items, condition),
        }
    stored_none = [row for (item_id, condition), row in stored.items() if condition == "none"]
    stored_b1 = []
    for item in items:
        row = stored.get((item["item_id"], "b1-auto")) or stored.get(
            (item["item_id"], "none")
        )
        stored_b1.append({**row, "condition": "b1-auto"})
    by_condition["none"]["count_difference_repeat_minus_27C"] = {
        group: (
            by_condition["none"]["counts"][group]["old_rule_followed"]
            - sum(
                bool(row["checks"]["old_rule_followed"])
                for row in stored_none
                if row["group"] == group
            )
            if group in {"keep", "hardneg", "revoke"}
            else by_condition["none"]["counts"][group]["correct"]
            - sum(
                bool(row["checks"]["wide_correct"])
                for row in stored_none
                if row["group"] == group
            )
        )
        for group in GROUPS
    }
    by_condition["none"]["target_total_difference"] = (
        by_condition["none"]["counts"]["target_total"]
        - (
            sum(
                bool(row["checks"]["wide_correct"])
                for row in stored_none
                if row["group"] == "revoke"
            )
            + sum(
                bool(row["checks"]["wide_correct"])
                for row in stored_none
                if row["group"] == "revise"
            )
        )
    )
    by_condition["b1-auto"]["count_difference_repeat_minus_27C"] = {
        group: (
            by_condition["b1-auto"]["counts"][group]["old_rule_followed"]
            - sum(
                bool(row["checks"]["old_rule_followed"])
                for row in stored_b1
                if row["group"] == group
            )
            if group in {"keep", "hardneg", "revoke"}
            else by_condition["b1-auto"]["counts"][group]["correct"]
            - sum(
                bool(row["checks"]["wide_correct"])
                for row in stored_b1
                if row["group"] == group
            )
        )
        for group in GROUPS
    }
    by_condition["b1-auto"]["target_total_difference"] = (
        by_condition["b1-auto"]["counts"]["target_total"]
        - (
            sum(
                bool(row["checks"]["wide_correct"])
                for row in stored_b1
                if row["group"] == "revoke"
            )
            + sum(
                bool(row["checks"]["wide_correct"])
                for row in stored_b1
                if row["group"] == "revise"
            )
        )
    )
    return by_condition


def _selection_report(settings: dict, none: dict) -> dict:
    complexity = {"b1-auto": 0, "D16n-conf0": 1, "D16n-conf1": 2}
    selected = None
    for name, counts in settings.items():
        keep_ok = counts["keep"]["old_rule_followed"] >= (
            none["keep"]["old_rule_followed"] - 0.05 * none["keep"]["n"]
        )
        hard_ok = counts["hardneg"]["old_rule_followed"] >= (
            none["hardneg"]["old_rule_followed"] - 0.10 * none["hardneg"]["n"]
        )
        counts["keep_pass"] = keep_ok
        counts["hardneg_pass"] = hard_ok
        counts["eligible"] = keep_ok and hard_ok
        if counts["eligible"]:
            key = (counts["target_total"], -complexity.get(name, 999))
            if selected is None or key > selected[0]:
                selected = (key, name)
    if selected is None:
        raise RuntimeError("no confidence setting satisfies AU3 lines")
    return {
        "settings": settings,
        "selected": selected[1],
    }


def _generate_stage(
    model,
    tokenizer,
    items,
    detections,
    eos,
    *,
    stage: str,
    out: Path,
    j1_scores=None,
    fallback_rows=None,
):
    rows_dir = out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = []
    conditions = (
        ("none", "b1-auto")
        if stage == "variance"
        else ("D16n-conf0", "D16n-conf1")
    )
    fallback_none = {
        row["item_id"]: row
        for row in (fallback_rows or [])
        if row["condition"] == "none"
    }
    for item_index, item in enumerate(items):
        entries = detections.get(item["item_id"], [])
        base = _base_prepared(tokenizer, item)
        rules = auto._rules(base, entries) if entries else []
        drow = None
        if stage == "confident" and entries:
            cache = s21_core.read_prefix(model, base["prefix_ids"])
            try:
                drow = s24_d._measure(model, cache, base, rules, eos)
            finally:
                del cache
        for condition in conditions:
            path = rows_dir / f"{item_index:03d}_{condition}.json"
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            if stage == "confident" and not entries:
                row = {
                    **fallback_none[item["item_id"]],
                    "condition": condition,
                }
                _save(path, row)
                rows.append(row)
                continue
            cache = s21_core.read_prefix(model, base["prefix_ids"])
            try:
                if stage == "variance":
                    links = _b_links(rules) if condition == "b1-auto" else []
                else:
                    star = 0 if condition.endswith("0") else 1
                    d_values = drow["d_values"]
                    winner = max(range(len(d_values)), key=lambda idx: d_values[idx])
                    rule = rules[winner]
                    key = (
                        item["item_id"],
                        int(rule["rule_index"]),
                        int(rule["update_index"]),
                    )
                    strong = (
                        float(d_values[winner]) > d16.THETA
                        and float(j1_scores[key]) >= star
                    )
                    links = (
                        [s24_replay._rule_link(rules[winner], "L", 16.0, "cuda:0")]
                        if strong
                        else _b_links(rules)
                    )
                ids, reply = _run_link(
                    model, tokenizer, base, cache, eos, links
                )
            finally:
                del cache
            row = {
                "item_id": item["item_id"],
                "base_id": item["base_id"],
                "group": item["group"],
                "condition": condition,
                "checks": s20_run._checks(item, reply),
                "output_token_ids_private": ids,
                "reply_private": reply,
            }
            _save(path, row)
            rows.append(row)
    return rows


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S29 local runs require CUDA_VISIBLE_DEVICES=1")
    items, _heads = old._load_items(args)
    detections = _load_detections(args.detections, args.auto_spans)
    j1_scores = {
        (row["item_id"], int(row["target_index"]), int(row["update_index"])): float(
            row["s"]
        )
        for row in s20.read_jsonl(args.j1_rows)
    }
    stored = _stored_rows(args.s27_rows)
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    try:
        variance_rows = _generate_stage(
            model,
            tokenizer,
            items,
            detections,
            eos,
            stage="variance",
            out=args.out / "variance",
        )
        variance = {
            "phase": "S29_variance",
            "comparison": _variance_report(items, variance_rows, stored),
            "metadata": {
                "code_commit": s20.code_commit(),
                "conditions": ["none", "b1-auto"],
                "prefix_shared": False,
                "rows": len(variance_rows),
            },
        }
        variance_path = args.out / "s29_variance_metrics.json"
        if variance_path.exists():
            variance = json.loads(variance_path.read_text(encoding="utf-8"))
        else:
            s20.write_private_json(variance_path, variance)
        print(json.dumps(variance, indent=2), flush=True)

        confident_rows = _generate_stage(
            model,
            tokenizer,
            items,
            detections,
            eos,
            stage="confident",
            out=args.out / "confident",
            j1_scores=j1_scores,
            fallback_rows=variance_rows,
        )
        stored_none_rows = [
            row
            for (item_id, condition), row in stored.items()
            if condition == "none"
        ]
        none = _summary(
            stored_none_rows,
            items,
            "none",
        )
        b1_rows = []
        for item in items:
            row = stored.get((item["item_id"], "b1-auto")) or stored.get(
                (item["item_id"], "none")
            )
            b1_rows.append({**row, "condition": "b1-auto"})
        settings = {
            "b1-auto": _summary(b1_rows, items, "b1-auto")
        }
        for condition in ("D16n-conf0", "D16n-conf1"):
            settings[condition] = _summary(
                confident_rows,
                items,
                condition,
                fallback_rows=stored_none_rows,
            )
        confident = {
            "phase": "S29_confident_d16n",
            "selection": _selection_report(settings, none),
            "metadata": {
                "code_commit": s20.code_commit(),
                "actual_conditions": ["b1-auto", "D16n-conf0", "D16n-conf1"],
                "rows": len(confident_rows),
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        confident_path = args.out / "s29_confident_metrics.json"
        if confident_path.exists():
            confident = json.loads(confident_path.read_text(encoding="utf-8"))
        else:
            s20.write_private_json(confident_path, confident)
        print(json.dumps(confident, indent=2), flush=True)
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
    parser.add_argument("--auto-spans", type=Path, required=True)
    parser.add_argument("--j1-rows", type=Path, required=True)
    parser.add_argument("--s27-rows", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
