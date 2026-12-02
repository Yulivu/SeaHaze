#!/usr/bin/env python3
"""Supplement 27B: choose the J1 detection method."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from scripts import s26_detect38 as detect
from scripts import s27_recheck
from scripts.s20_common import code_commit
from scripts.s22_chain_filter import chain_filter


def fixed_parse(text: str | None) -> bool | None:
    if text is None:
        return None
    value = str(text)
    while True:
        cleaned = re.sub(r"^\s*(?:<[^>]+>|[^\w\s])+", "", value)
        if cleaned == value:
            break
        value = cleaned
    match = re.search(r"[A-Za-z]+", value)
    return bool(match and match.group(0).lower() == "yes")


def _load_jsonl(path: Path, key_fields):
    rows = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[tuple(row[field] for field in key_fields)] = row
    return rows


def _method_pairs(rows, decisions, generated, method, threshold):
    output = defaultdict(set)
    for key, row in rows.items():
        if method == "original":
            changed = bool(decisions.get(key))
        elif method == "fixed":
            sample = generated.get(key)
            parsed = fixed_parse(sample.get("generated_text_private")) if sample else None
            changed = parsed if parsed is not None else row["first_token_class"] == "yes"
        elif method == "score":
            changed = threshold is not None and float(row["s"]) > float(threshold)
        else:
            raise ValueError(method)
        if changed:
            output[row["item_id"]].add((row["target_index"], row["update_index"]))
    return output


def _metrics(items, pairs):
    filtered = {
        item["item_id"]: chain_filter(pairs.get(item["item_id"], set()))
        for item in items
    }
    true_keys = {
        item["item_id"]: (
            int(item["rule_index"]),
            int(item["annotated_update_index"]),
        )
        for item in items
        if item["group"] in {"revoke", "revise"}
    }
    recall = sum(
        pair in filtered[item_id]
        for item_id, pair in true_keys.items()
    )
    output = {"recall": recall, "recall_n": 134}
    for group in ("keep", "hardneg"):
        output[group] = sum(
            any(target == int(item["rule_index"]) for target, _ in filtered[item["item_id"]])
            for item in items
            if item["group"] == group
        )
    output["keep_pass"] = output["keep"] <= 4
    output["hardneg_pass"] = output["hardneg"] <= 8
    output["eligible"] = output["keep_pass"] and output["hardneg_pass"]
    output["filtered"] = filtered
    return output


def _choose_threshold(items, rows, decisions, generated):
    values = sorted(float(row["s"]) for row in rows.values())
    low, high = 0, len(values) - 1
    answer = None
    while low <= high:
        middle = (low + high) // 2
        threshold = values[middle]
        metrics = _metrics(
            items,
            _method_pairs(rows, decisions, generated, "score", threshold),
        )
        if metrics["eligible"]:
            answer = threshold
            high = middle - 1
        else:
            low = middle + 1
    return answer


def run(args) -> int:
    items, _heads = detect._load_items(args)
    profiles = {
        item["item_id"]: json.loads(
            (args.profiles / f"{item['item_id'].replace('|', '_')}.json").read_text(
                encoding="utf-8"
            )
        )
        for item in items
    }
    headset = json.loads(args.headset.read_text(encoding="utf-8"))["selected"]
    jobs, _missing = s27_recheck._jobs(items, profiles, headset)
    ranks = {
        (job["item_id"], job["target_index"], job["update_index"]): job["rank"]
        for job in jobs
    }
    rows = _load_jsonl(
        args.recheck,
        ("item_id", "target_index", "update_index"),
    )
    generated_rows = _load_jsonl(
        args.generated,
        ("item_id", "target_index", "update_index"),
    )
    decisions_rows = json.loads(args.old_decisions.read_text(encoding="utf-8"))
    decisions = {
        (row["item_id"], int(row["target_index"]), int(row["update_index"])): bool(
            row["j1_yes"]
        )
        for row in decisions_rows
    }
    threshold = _choose_threshold(items, rows, decisions, generated_rows)
    methods = {}
    for method in ("original", "fixed", "score"):
        selected_threshold = threshold if method == "score" else None
        metrics = _metrics(
            items,
            _method_pairs(
                rows, decisions, generated_rows, method, selected_threshold
            ),
        )
        methods[method] = {
            key: value for key, value in metrics.items() if key != "filtered"
        }
    rank_order = {"original": 0, "fixed": 1, "score": 2}
    eligible = [
        method for method in ("original", "fixed", "score") if methods[method]["eligible"]
    ]
    if not eligible:
        raise RuntimeError("no J1 detection method satisfies keep/hard-negative caps")
    selected = max(
        eligible,
        key=lambda method: (methods[method]["recall"], -rank_order[method]),
    )
    selected_pairs = _method_pairs(
        rows,
        decisions,
        generated_rows,
        selected,
        threshold if selected == "score" else None,
    )
    filtered = {
        item["item_id"]: chain_filter(selected_pairs.get(item["item_id"], set()))
        for item in items
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    detection_path = args.out / "selected_detections_private.jsonl"
    with detection_path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for item in items:
            for target, update in sorted(filtered[item["item_id"]]):
                key = (item["item_id"], target, update)
                row = rows[key]
                handle.write(
                    json.dumps(
                        {
                            "item_id": item["item_id"],
                            "group": item["group"],
                            "base_id": item["base_id"],
                            "target_index": target,
                            "update_index": update,
                            "rank": ranks.get(key, 0),
                            "method": selected,
                            "j1_yes": decisions.get(key),
                            "s": row["s"],
                            "detections_private": [],
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
    report = {
        "phase": "S27_select",
        "methods": methods,
        "selected": selected,
        "threshold": threshold if selected == "score" else None,
        "selected_detections": sum(len(value) for value in filtered.values()),
        "metadata": {
            "code_commit": code_commit(),
            "recheck_rows": len(rows),
            "generated_rows": len(generated_rows),
        },
    }
    s27_recheck._save(args.out / "s27_selection.json", report)
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--headset", type=Path, required=True)
    parser.add_argument("--old-decisions", type=Path, required=True)
    parser.add_argument("--recheck", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
