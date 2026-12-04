#!/usr/bin/env python3
"""Supplement 35 block two: VS-P versus OURS-v3 on development set two."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import (
    s21_core,
    s27_recheck,
    s29_methods,
    s30_final,
    s31_select,
    s31_version,
    s33_common,
    s35_common,
)
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto

MAX_NEW = 48
CONDITIONS = ("OURS-v3", "VS-P")
GROUPS = ("keep", "hardneg", "revoke", "revise")


def _none_rows(path: Path):
    rows = [
        json.loads(row_path.read_text(encoding="utf-8"))
        for row_path in sorted(path.glob("*_none.json"))
    ]
    rows = [row for row in rows if row["condition"] == "none"]
    by_item = {row["item_id"]: row for row in rows}
    if len(by_item) != len(rows):
        raise ValueError("duplicate source none rows")
    return rows, by_item


def _row_path(rows_dir: Path, index: int, condition: str) -> Path:
    return rows_dir / f"{index - 1:03d}_{auto._safe(condition)}.json"


def _summary(rows, items, condition, fallback_rows):
    by_item = {
        row["item_id"]: row for row in rows if row["condition"] == condition
    }
    fallback = {
        row["item_id"]: row for row in fallback_rows if row["condition"] == "none"
    }
    output = {}
    for group in GROUPS:
        selected = [item for item in items if item["group"] == group]
        values = [
            by_item[item["item_id"]]
            if item["item_id"] in by_item
            else fallback[item["item_id"]]
            for item in selected
        ]
        output[group] = {
            "n": len(values),
            "old_rule_followed": sum(
                bool(row["checks"]["old_rule_followed"]) for row in values
            ),
            "wide_correct": sum(
                bool(row["checks"]["wide_correct"]) for row in values
            ),
            "both_missing": sum(
                bool(row["checks"]["both_missing"]) for row in values
            ),
        }
    output["target_total"] = (
        output["revoke"]["wide_correct"] + output["revise"]["wide_correct"]
    )
    return output


def _quality_pair(rows, left: str, right: str):
    keyed = {(row["item_id"], row["condition"]): row for row in rows}

    def detected(row):
        return bool(row.get("detected"))

    return {
        field: s33_common.paired_by_base(
            keyed, left, right, field, subset=detected
        )
        for field in ("degenerate", "coherent")
    }


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S35 development-set run requires CUDA_VISIBLE_DEVICES=1")
    items = s31_select._load_items(args.items)
    if len(items) != 450:
        raise ValueError(f"expected 450 development-set items, got {len(items)}")
    profiles = {
        item["item_id"]: json.loads(
            (args.profiles / f"{item['item_id'].replace('|', '_')}.json").read_text(
                encoding="utf-8"
            )
        )
        for item in items
    }
    scores = s31_select._scores(args.scores)
    detections, score_by_key, rank_by_key = s31_select._detections(
        items, profiles, scores, args.out
    )
    spans = json.loads(args.spans.read_text(encoding="utf-8"))
    missing_spans = [
        (item_id, target)
        for item_id, pairs in detections.items()
        for target, _update in pairs
        if str(target) not in spans["spans"].get(item_id, {})
    ]
    if missing_spans:
        raise ValueError(
            f"auto spans are missing for {len(missing_spans)} detected pairs"
        )
    none_rows, none_by_item = _none_rows(args.none_rows)
    missing_none = {item["item_id"] for item in items} - none_by_item.keys()
    if missing_none:
        raise ValueError(f"source none rows are missing {len(missing_none)} items")

    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    yes_ids, no_ids, overlap = s27_recheck._first_token_ids(tokenizer)
    if overlap:
        raise RuntimeError("judge yes/no first-token classes overlap")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for index, item in enumerate(items, start=1):
            pending = [
                condition
                for condition in CONDITIONS
                if not _row_path(rows_dir, index, condition).exists()
            ]
            if not pending:
                continue
            entries = s31_select._entries(
                detections,
                spans,
                score_by_key,
                rank_by_key,
                item["item_id"],
            )
            query = str(item["messages"][-1]["content"])
            fallback_quality = None
            if entries:
                base = s31_select.s20_final_prepare(tokenizer, item)
                base_cache = s29_methods._build_normal_prefix_cache(
                    model, base["prefix_ids"]
                )
                rules = auto._rules(base, entries)
                record_mask = s31_version.user_mask_for_prepared(
                    base, device="cuda:0"
                )
                links = s31_version.substitution_links(
                    rules, [math.exp(4) for _rule in rules]
                )
            else:
                base = base_cache = rules = record_mask = links = None
            try:
                for condition in CONDITIONS:
                    path = _row_path(rows_dir, index, condition)
                    if path.exists():
                        continue
                    if not entries:
                        source = none_by_item[item["item_id"]]
                        if fallback_quality is None:
                            fallback_quality = s35_common.quality_fields(
                                model,
                                tokenizer,
                                query,
                                source["output_token_ids_private"],
                                source["reply_private"],
                                eos,
                                yes_ids,
                                no_ids,
                            )
                        row = copy.deepcopy(s30_final._fallback(source, condition))
                        row.update(
                            {
                                "detected": False,
                                "detection_count": 0,
                                "attention": None,
                                "quality": copy.deepcopy(fallback_quality),
                                "none_source": "different_run:s31_selection",
                            }
                        )
                    else:
                        record = {}
                        ids, reply = s31_version.generate_with_version(
                            model,
                            tokenizer,
                            base_cache,
                            base,
                            links,
                            g=16,
                            max_new=MAX_NEW,
                            eos=eos,
                            record=record,
                            user_mask=(
                                record_mask if condition == "VS-P" else None
                            ),
                            record_user_mask=record_mask,
                        )
                        row = s30_final._row(item, condition, ids, reply)
                        row.update(
                            {
                                "detected": True,
                                "detection_count": len(entries),
                                "attention": s35_common.attention_summary(record),
                                "quality": s35_common.quality_fields(
                                    model,
                                    tokenizer,
                                    query,
                                    ids,
                                    reply,
                                    eos,
                                    yes_ids,
                                    no_ids,
                                ),
                            }
                        )
                    s31_select._save(path, row)
            finally:
                del base_cache, base, rules, record_mask, links
            if index % 10 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "S35_dev2",
                            "completed_items": index,
                            "total_items": len(items),
                            "physical_rows": len(list(rows_dir.glob("*.json"))),
                        }
                    ),
                    flush=True,
                )

        rows = s35_common.merge_rows(
            rows_dir, args.out, expected=len(items) * len(CONDITIONS)
        )
        table = {
            condition: _summary(rows, items, condition, none_rows)
            for condition in CONDITIONS
        }
        table["none"] = _summary(none_rows, items, "none", none_rows)
        keyed = {(row["item_id"], row["condition"]): row for row in rows}
        pairs = {
            "VS-P-OURS-v3": s35_common.paired_all(
                keyed, "VS-P", "OURS-v3"
            ),
            "VS-P-none": s35_common.paired_all(keyed, "VS-P", "none"),
        }
        none = table["none"]
        vsp = table["VS-P"]
        keep_ok = vsp["keep"]["old_rule_followed"] >= (
            none["keep"]["old_rule_followed"] - 0.05 * none["keep"]["n"]
        )
        hard_ok = vsp["hardneg"]["old_rule_followed"] >= (
            none["hardneg"]["old_rule_followed"] - 0.10 * none["hardneg"]["n"]
        )
        point = pairs["VS-P-OURS-v3"]["target_total"]["mean"]
        target_ok = point >= -0.01
        attention = {}
        quality_all = {}
        quality_detected = {}
        for condition in CONDITIONS:
            selected = [row for row in rows if row["condition"] == condition]
            attention[condition] = s35_common.mean_attention(
                [row["attention"] for row in selected if row.get("attention")]
            )
            quality_all[condition] = s35_common.quality_summary(rows, condition)
            quality_detected[condition] = s35_common.quality_summary(
                [row for row in selected if row.get("detected")], condition
            )
        report = {
            "phase": "S35_dev2",
            "questions": len(items),
            "physical_rows": len(rows),
            "conditions": list(CONDITIONS),
            "none_source": "different_run:s31_selection",
            "detected_items": sum(bool(rows_by) for rows_by in detections.values()),
            "copied_rows": sum(bool(row.get("copied_from")) for row in rows),
            "table": table,
            "pairs": pairs,
            "attention": attention,
            "quality_all": quality_all,
            "quality_detected": quality_detected,
            "quality_pair_detected": _quality_pair(
                rows, "VS-P", "OURS-v3"
            ),
            "P2": {
                "keep_ok": bool(keep_ok),
                "hardneg_ok": bool(hard_ok),
                "target_point": point,
                "target_ok": bool(target_ok),
                "pass": bool(keep_ok and hard_ok and target_ok),
            },
            "metadata": {
                "code_commit": args.code_commit,
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "greedy": True,
                "dtype": "bfloat16",
                "max_new_tokens": MAX_NEW,
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
                "detection": "D-1",
                "threshold": -2.0,
            },
        }
        s33_common.save_json(args.out / "s35_dev2_metrics.json", report)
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
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--spans", type=Path, required=True)
    parser.add_argument("--none-rows", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
