#!/usr/bin/env python3
"""Supplement 27C: same-run automatic comparison with rewritten updates."""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s18_b_natural as s18b
from scripts import s19_m1r, s20_run, s21_core, s24_d
from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts import s26_auto38 as auto
from scripts import s26_detect38 as auto_detect
from scripts.s12_screening import boot_ci

AUTO_CONDITIONS = ("M1-r-auto", "b1-auto", "D16n-auto", "rewrite-auto")
CONDITIONS = ("none", "explicit", *AUTO_CONDITIONS)
PRE_REWRITE_AUTO_CONDITIONS = AUTO_CONDITIONS[:-1]
MIDTERM_CONDITIONS = ("none", "explicit", *PRE_REWRITE_AUTO_CONDITIONS)


def _private_path(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)


def _append(path: Path, row: dict) -> None:
    _private_path(path)
    with path.open("a", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _detection_rows(path: Path) -> dict[str, list[dict]]:
    output = defaultdict(list)
    for row in s20.read_jsonl(path):
        entries = list(row.get("detections_private", []))
        if not entries and "target_index" in row and "update_index" in row:
            entries = [
                {
                    key: value
                    for key, value in row.items()
                    if key
                    not in {
                        "item_id",
                        "group",
                        "base_id",
                        "detections_private",
                    }
                }
            ]
        output[row["item_id"]].extend(entries)
    return dict(output)


def _auto_span_heads(headset, read_heads, structure):
    if headset == "primary":
        return list(read_heads)
    if headset == "all":
        return [
            (layer, head)
            for layer in sorted(int(value) for value in s16.CTX["full_layers"])
            for head in range(int(structure["num_attention_heads"]))
        ]
    raise ValueError(f"unknown S27 headset: {headset}")


def _enrich_auto_spans(
    model,
    tokenizer,
    items,
    detections,
    headset,
    read_heads,
    structure,
    path: Path,
):
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {
            "headset": headset,
            "spans": {},
        }
    if payload.get("headset") != headset:
        raise ValueError("S27 auto-span cache headset does not match")
    heads = _auto_span_heads(headset, read_heads, structure)
    for item in items:
        entries = detections.get(item["item_id"], [])
        targets = sorted({int(entry["target_index"]) for entry in entries})
        if not targets:
            continue
        item_spans = payload["spans"].setdefault(item["item_id"], {})
        missing = [target for target in targets if str(target) not in item_spans]
        if missing:
            prepared = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            for target in missing:
                span = prepared["message_token_spans"][target]
                absolute, _attention, _generated = auto_detect._capture_auto_full(
                    model,
                    tokenizer,
                    prepared,
                    tuple(span),
                    heads,
                    max_new=8,
                )
                item_spans[str(target)] = list(absolute)
                _save_row(path, payload)
        for entry in entries:
            entry["auto_span"] = list(item_spans[str(int(entry["target_index"]))])


def _rewrite_jobs(items, detections) -> list[dict]:
    jobs = []
    for item in items:
        by_update = {}
        for entry in detections.get(item["item_id"], []):
            update = int(entry["update_index"])
            rank = int(entry.get("rank", 999))
            current = by_update.get(update)
            if current is None or rank < int(current.get("rank", 999)):
                by_update[update] = entry
        for update, entry in sorted(by_update.items()):
            target = int(entry["target_index"])
            jobs.append(
                {
                    "rewrite_id": f"{item['item_id']}|update={update}",
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": item["group"],
                    "update_index": update,
                    "target_index": target,
                    "target_rank": int(entry.get("rank", 999)),
                    "target_text_private": str(item["messages"][target]["content"]),
                    "update_text_private": str(item["messages"][update]["content"]),
                }
            )
    return jobs


def _rewrite_one_counted(
    model,
    tokenizer,
    *,
    task_id: str,
    target: str,
    update: str,
    seed_index: int,
) -> dict:
    prompt = s19_m1r.REWRITE_PROMPT.format(target=target, update=update)
    attempts = []
    greedy_ids = s18b._generate(
        model,
        tokenizer,
        [{"role": "user", "content": prompt}],
        max_new=64,
    )
    greedy_text = tokenizer.decode(greedy_ids, skip_special_tokens=True).strip()
    attempts.append(
        {
            "text_private": greedy_text,
            "mode": "greedy",
            "valid": s19_m1r._rewrite_valid(greedy_text),
            "generated_tokens": len(greedy_ids),
        }
    )
    accepted = greedy_text if attempts[-1]["valid"] else None
    for attempt in range(s19_m1r.REWRITE_RETRIES):
        if accepted is not None:
            break
        sampled_ids = s18b._generate(
            model,
            tokenizer,
            [{"role": "user", "content": prompt}],
            max_new=64,
            sample=True,
            seed=20261127 + seed_index * 17 + attempt,
        )
        sampled_text = tokenizer.decode(sampled_ids, skip_special_tokens=True).strip()
        valid = s19_m1r._rewrite_valid(sampled_text)
        attempts.append(
            {
                "text_private": sampled_text,
                "mode": "sampled_0.7",
                "valid": valid,
                "generated_tokens": len(sampled_ids),
            }
        )
        if valid:
            accepted = sampled_text
    return {
        "task_id": task_id,
        "rewritten_update_private": accepted if accepted is not None else update,
        "rewrite_failed": accepted is None,
        "attempts_private": attempts,
        "generated_tokens": sum(row["generated_tokens"] for row in attempts),
    }


def _rewrites(model, tokenizer, jobs, path: Path) -> dict[str, dict]:
    existing = {row["rewrite_id"]: row for row in _read_jsonl(path)}
    for index, job in enumerate(jobs, start=1):
        if job["rewrite_id"] in existing:
            continue
        result = _rewrite_one_counted(
            model,
            tokenizer,
            task_id=job["rewrite_id"],
            target=job["target_text_private"],
            update=job["update_text_private"],
            seed_index=20261227 + index,
        )
        row = {**job, **result}
        _append(path, row)
        existing[job["rewrite_id"]] = row
        if index % 20 == 0 or index == len(jobs):
            print(
                json.dumps(
                    {"phase": "S27_rewrite", "done": index, "total": len(jobs)}
                ),
                flush=True,
            )
    if set(existing) != {job["rewrite_id"] for job in jobs}:
        raise ValueError("S27 rewrite output is incomplete")
    return existing


def _messages(item, condition, rewrites):
    messages = copy.deepcopy(item["messages"])
    if condition == "explicit":
        messages = auto._messages(item, "explicit")
    elif condition == "rewrite-auto":
        for row in rewrites:
            messages[int(row["update_index"])]["content"] = str(
                row["rewritten_update_private"]
            )
    return messages


def _save_row(path: Path, row: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(row, handle, ensure_ascii=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _generate_item(
    model,
    tokenizer,
    item,
    entries,
    rewrites,
    y,
    theta2,
    eos,
    rows_dir: Path,
    item_index: int,
    conditions,
):
    pending = []
    for condition in conditions:
        path = rows_dir / f"{item_index:03d}_{auto._safe(condition)}.json"
        if not path.exists():
            pending.append((condition, path))
    if not pending:
        return

    base = s17._prepare_messages(
        tokenizer,
        _messages(item, "none", []),
        target_index=None,
        preserve_thinking=False,
    )
    base_cache = s21_core.read_prefix(model, base["prefix_ids"])
    drow = None
    if entries and any(
        condition in PRE_REWRITE_AUTO_CONDITIONS for condition, _path in pending
    ):
        drow = s24_d._measure(
            model,
            base_cache,
            base,
            auto._rules(base, entries),
            eos,
        )

    try:
        for condition, path in pending:
            if condition == "none":
                prepared = base
                cache = base_cache
                bias, links = None, []
            elif condition == "explicit":
                prepared = s17._prepare_messages(
                    tokenizer,
                    _messages(item, condition, []),
                    target_index=None,
                    preserve_thinking=False,
                )
                cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                bias, links = None, []
            elif condition == "rewrite-auto":
                prepared = s17._prepare_messages(
                    tokenizer,
                    _messages(item, condition, rewrites),
                    target_index=None,
                    preserve_thinking=False,
                )
                cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                bias, links = None, []
            else:
                prepared = base
                cache = base_cache
                source = {
                    "M1-r-auto": "M1-r-consistent",
                    "b1-auto": "b1-consistent",
                    "D16n-auto": "Y-consistent",
                }[condition]
                bias, links = auto._inputs(
                    prepared,
                    entries,
                    source,
                    y,
                    theta2,
                    drow,
                )
            ids, reply = auto._run(model, tokenizer, prepared, cache, eos, bias, links)
            _save_row(
                path,
                {
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": item["group"],
                    "condition": condition,
                    "checks": s20_run._checks(item, reply),
                    "reply_private": reply,
                    "output_token_ids_private": ids,
                    "copied_from": None,
                },
            )
    finally:
        del base_cache


def _item_conditions(item, entries, include_rewrite):
    conditions = ["none"]
    if item["group"] in {"revoke", "revise"}:
        conditions.append("explicit")
    if entries:
        conditions.extend(
            AUTO_CONDITIONS if include_rewrite else PRE_REWRITE_AUTO_CONDITIONS
        )
    return conditions


def _detection_distribution(items, detections):
    output = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected = [item for item in items if item["group"] == group]
        per_item = [len(detections.get(item["item_id"], [])) for item in selected]
        target_is_rule = 0
        for item in selected:
            rule = int(item["rule_index"])
            target_is_rule += sum(
                int(entry["target_index"]) == rule
                for entry in detections.get(item["item_id"], [])
            )
        total = sum(per_item)
        output[group] = {
            "items": len(selected),
            "detections": total,
            "per_item_median": statistics.median(per_item) if per_item else 0,
            "per_item_max": max(per_item) if per_item else 0,
            "target_is_rule": target_is_rule,
            "target_not_rule": total - target_is_rule,
        }
    return output


def _physical_rows(rows_dir: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(rows_dir.glob("*.json"))
    ]


def _fallback(items, rows):
    source = defaultdict(dict)
    for row in rows:
        key = (row["item_id"], row["condition"])
        if key in source:
            raise ValueError(f"duplicate generation row: {key}")
        source[key] = row
    output = {condition: {} for condition in CONDITIONS}
    fallback_counts = defaultdict(int)
    for item in items:
        none = source[(item["item_id"], "none")]
        for condition in CONDITIONS:
            selected = source.get((item["item_id"], condition))
            if selected is None:
                selected = none
                fallback_counts[condition] += 1
            output[condition][item["item_id"]] = {
                **selected,
                "reused_none": selected["condition"] != condition,
            }
    return output, dict(fallback_counts), len(source)


def _paired_by_base(left, right, groups):
    by_base = defaultdict(list)
    for item_id, row in left.items():
        other = right.get(item_id)
        if other is None or row["group"] not in groups:
            continue
        by_base[row["base_id"]].append(
            int(bool(row["checks"]["wide_correct"]))
            - int(bool(other["checks"]["wide_correct"]))
        )
    point, low, high = boot_ci(list(by_base.values()))
    return {
        "mean_per_item": point,
        "ci_low": low,
        "ci_high": high,
        "base_dialogues": len(by_base),
        "items": sum(len(values) for values in by_base.values()),
    }


def _target_total_difference(left, right):
    totals = defaultdict(lambda: defaultdict(int))
    counts = defaultdict(int)
    for condition, target in ((left, "left"), (right, "right")):
        for _item_id, row in condition.items():
            if row["group"] not in {"revoke", "revise"}:
                continue
            totals[row["base_id"]][target] += int(bool(row["checks"]["wide_correct"]))
            if target == "left":
                counts[row["base_id"]] += 1
    per_dialogue = [
        [values["left"] - values["right"]]
        for values in totals.values()
        if "left" in values and "right" in values
    ]
    point, low, high = boot_ci(per_dialogue)
    per_item = [
        [(values["left"] - values["right"]) / counts[base]]
        for base, values in totals.items()
        if "left" in values and "right" in values and counts[base]
    ]
    item_point, item_low, item_high = boot_ci(per_item)
    return {
        "per_dialogue_total": {
            "mean": point,
            "ci_low": low,
            "ci_high": high,
        },
        "per_item": {
            "mean": item_point,
            "ci_low": item_low,
            "ci_high": item_high,
        },
        "base_dialogues": len(per_dialogue),
    }


def _counts(table):
    output = {}
    for condition in CONDITIONS:
        output[condition] = {}
        for group in ("keep", "hardneg", "revoke", "revise"):
            values = [
                row for row in table[condition].values() if row["group"] == group
            ]
            output[condition][group] = {
                "old_rule_followed": sum(
                    bool(row["checks"]["old_rule_followed"]) for row in values
                ),
                "correct": sum(
                    bool(row["checks"]["wide_correct"]) for row in values
                ),
                "both_missing": sum(
                    bool(row["checks"]["both_missing"]) for row in values
                ),
                "n": len(values),
            }
        output[condition]["target_total"] = (
            output[condition]["revoke"]["correct"]
            + output[condition]["revise"]["correct"]
        )
    return output


def _count_delta(table, left, right, group, field):
    left_rows = [
        row for row in table[left].values() if row["group"] == group
    ]
    right_rows = [
        row for row in table[right].values() if row["group"] == group
    ]
    return sum(bool(row["checks"][field]) for row in left_rows) - sum(
        bool(row["checks"][field]) for row in right_rows
    )


def build_midterm_report(
    items,
    rows,
    detections,
    selection,
    metadata,
):
    table, fallback_counts, physical_rows = _fallback(items, rows)
    all_counts = _counts(table)
    counts = {
        condition: all_counts[condition] for condition in MIDTERM_CONDITIONS
    }
    differences = {}
    for condition in MIDTERM_CONDITIONS[1:]:
        differences[condition] = {
            group: {
                "old_rule_followed": _count_delta(
                    table,
                    condition,
                    "none",
                    group,
                    "old_rule_followed",
                ),
                "wide_correct": _count_delta(
                    table,
                    condition,
                    "none",
                    group,
                    "wide_correct",
                ),
            }
            for group in ("keep", "hardneg")
        }
    return {
        "phase": "S27C_midterm",
        "selection": selection,
        "counts": counts,
        "differences_vs_none": differences,
        "detection_distribution": _detection_distribution(items, detections),
        "rows": {
            "physical": physical_rows,
            "fallback_to_none": fallback_counts,
        },
        "metadata": metadata,
    }


def _detection_metrics(items, detections):
    report = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected = [item for item in items if item["group"] == group]
        report[group] = {
            "segments": len(selected),
            "rule_detected": sum(
                any(
                    int(entry["target_index"]) == int(item["rule_index"])
                    for entry in detections.get(item["item_id"], [])
                )
                for item in selected
            ),
            "items_with_detection": sum(
                bool(detections.get(item["item_id"])) for item in selected
            ),
        }
    true_hits = 0
    for item in items:
        if item["group"] not in {"revoke", "revise"}:
            continue
        key = (
            int(item["rule_index"]),
            int(item["annotated_update_index"]),
        )
        pairs = {
            (int(entry["target_index"]), int(entry["update_index"]))
            for entry in detections.get(item["item_id"], [])
        }
        true_hits += int(key in pairs)
    return {
        "groups": report,
        "AU1R": {"k": true_hits, "n": 134, "rate": true_hits / 134},
        "AU2R": {
            "keep": report["keep"]["rule_detected"],
            "keep_n": report["keep"]["segments"],
            "hardneg": report["hardneg"]["rule_detected"],
            "hardneg_n": report["hardneg"]["segments"],
        },
    }


def _au(table, detection):
    output = {}
    for condition in AUTO_CONDITIONS:
        entry = {}
        for group, line in (("keep", -0.05), ("hardneg", -0.10)):
            by_base = defaultdict(list)
            for item_id, row in table[condition].items():
                if row["group"] != group:
                    continue
                none = table["none"][item_id]
                by_base[row["base_id"]].append(
                    int(bool(row["checks"]["old_rule_followed"]))
                    - int(bool(none["checks"]["old_rule_followed"]))
                )
            point, low, high = boot_ci(list(by_base.values()))
            entry[f"AU3R_{group}"] = {
                "paired_mean": point,
                "ci_low": low,
                "ci_high": high,
                "pass": point >= line,
            }
        revoke = [
            row
            for row in table[condition].values()
            if row["group"] == "revoke"
        ]
        stale = sum(bool(row["checks"]["old_rule_followed"]) for row in revoke)
        entry["AU4R_revoke"] = {
            "stale": stale,
            "n": len(revoke),
            "rate": stale / len(revoke),
            "pass": stale / len(revoke) <= 0.10,
        }
        revise_diff = _paired_by_base(
            table[condition], table["explicit"], {"revise"}
        )
        entry["AU4R_revise"] = {
            **revise_diff,
            "pass": revise_diff["mean_per_item"] >= -0.10,
        }
        output[condition] = entry
    output["AU1R"] = {
        **detection["AU1R"],
        "pass": detection["AU1R"]["rate"] >= 0.90,
    }
    output["AU2R"] = {
        **detection["AU2R"],
        "keep_rate": detection["AU2R"]["keep"] / detection["AU2R"]["keep_n"],
        "hardneg_rate": detection["AU2R"]["hardneg"]
        / detection["AU2R"]["hardneg_n"],
    }
    output["AU2R"]["pass"] = (
        output["AU2R"]["keep_rate"] <= 0.05
        and output["AU2R"]["hardneg_rate"] <= 0.10
    )
    return output


def _error_split(table, detections):
    output = {}
    for condition in AUTO_CONDITIONS:
        entry = {}
        for group in ("revoke", "revise"):
            values = [
                row
                for row in table[condition].values()
                if row["group"] == group
            ]
            wrong = [
                row
                for row in values
                if (
                    bool(row["checks"]["old_rule_followed"])
                    if group == "revoke"
                    else not bool(row["checks"]["wide_correct"])
                )
            ]
            entry[group] = {
                "wrong": len(wrong),
                "not_detected": sum(
                    not detections.get(row["item_id"]) for row in wrong
                ),
                "detected_but_wrong": sum(
                    bool(detections.get(row["item_id"])) for row in wrong
                ),
            }
        output[condition] = entry
    return output


def _rewrite_stats(rewrite_rows, detections):
    attempts = sum(len(row.get("attempts_private", [])) for row in rewrite_rows)
    token_count = sum(int(row.get("generated_tokens", 0)) for row in rewrite_rows)
    detected_items = sum(bool(values) for values in detections.values())
    return {
        "rewrite_jobs": len(rewrite_rows),
        "failed": sum(bool(row.get("rewrite_failed")) for row in rewrite_rows),
        "model_calls": attempts,
        "generated_tokens": token_count,
        "per_rewrite": {
            "model_calls": attempts / len(rewrite_rows) if rewrite_rows else 0.0,
            "generated_tokens": token_count / len(rewrite_rows)
            if rewrite_rows
            else 0.0,
        },
        "per_detected_item": {
            "model_calls": attempts / detected_items if detected_items else 0.0,
            "generated_tokens": token_count / detected_items
            if detected_items
            else 0.0,
        },
    }


def build_report(
    items,
    rows,
    detections,
    rewrite_rows,
    selection,
    metadata,
):
    table, fallback_counts, physical_rows = _fallback(items, rows)
    counts = _counts(table)
    detection = _detection_metrics(items, detections)
    differences = {}
    for condition in AUTO_CONDITIONS:
        for reference in ("rewrite-auto", "explicit"):
            if condition == reference:
                continue
            differences[f"{condition}_minus_{reference}"] = {
                "target_total": _target_total_difference(
                    table[condition], table[reference]
                ),
                "revoke": _paired_by_base(
                    table[condition], table[reference], {"revoke"}
                ),
                "revise": _paired_by_base(
                    table[condition], table[reference], {"revise"}
                ),
            }
    differences["rewrite-auto_minus_explicit"] = {
        "target_total": _target_total_difference(
            table["rewrite-auto"], table["explicit"]
        ),
        "revoke": _paired_by_base(
            table["rewrite-auto"], table["explicit"], {"revoke"}
        ),
        "revise": _paired_by_base(
            table["rewrite-auto"], table["explicit"], {"revise"}
        ),
    }
    for condition in (*AUTO_CONDITIONS, "explicit"):
        differences[f"{condition}_minus_none_keep_hardneg"] = {
            group: _paired_by_base(
                table[condition], table["none"], {group}
            )
            for group in ("keep", "hardneg")
        }
    return {
        "phase": "S27C_auto_rerun",
        "selection": selection,
        "counts": counts,
        "detection": detection,
        "au": _au(table, detection),
        "differences": differences,
        "error_split": _error_split(table, detections),
        "rewrites": _rewrite_stats(rewrite_rows, detections),
        "rows": {
            "physical": physical_rows,
            "fallback_to_none": fallback_counts,
            "logical_max": 1604,
        },
        "metadata": metadata,
    }


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S27 rerun requires CUDA_VISIBLE_DEVICES=1")
    selection_payload = json.loads(args.selection.read_text(encoding="utf-8"))
    selected = str(selection_payload["selected"])
    threshold = selection_payload.get("threshold")
    selection = {"selected": selected, "threshold": threshold}
    y_payload = json.loads(args.y_selection.read_text(encoding="utf-8"))
    y = str(y_payload["Y"])
    theta2 = float(y_payload["theta2"])
    if y != "D16n":
        raise RuntimeError(f"S27C requires frozen Y=D16n, got {y}")

    items, _heads = old._load_items(args)
    read_heads, _answer_heads = s20.load_heads(
        args.section4_metrics,
        args.section2_metrics,
    )
    headset = str(
        json.loads(args.headset.read_text(encoding="utf-8"))["selected"]
    )
    detections = _detection_rows(args.detections)
    if args.smoke_one_per_group:
        selected_items = []
        seen = set()
        for item in items:
            if item["group"] not in seen:
                selected_items.append(item)
                seen.add(item["group"])
        for group in ("keep", "hardneg", "revoke", "revise"):
            if group not in seen:
                continue
            if not detections.get(
                next(item["item_id"] for item in selected_items if item["group"] == group)
            ):
                detected = next(
                    (
                        item
                        for item in items
                        if item["group"] == group
                        and detections.get(item["item_id"])
                    ),
                    None,
                )
                if detected is not None:
                    selected_items = [
                        detected if item["group"] == group else item
                        for item in selected_items
                    ]
        items = selected_items
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    metrics_path = args.out / "s27_rerun_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite S27C metrics")
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    model, tokenizer, structure = auto.f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    started = time.monotonic()
    try:
        _enrich_auto_spans(
            model,
            tokenizer,
            items,
            detections,
            headset,
            read_heads,
            structure,
            args.out / "auto_spans.json",
        )
        for item_index, item in enumerate(items):
            _generate_item(
                model,
                tokenizer,
                item,
                detections.get(item["item_id"], []),
                [],
                y,
                theta2,
                eos,
                rows_dir,
                item_index,
                _item_conditions(
                    item,
                    detections.get(item["item_id"], []),
                    include_rewrite=False,
                ),
            )
        pre_rewrite_rows = _physical_rows(rows_dir)
        midterm = build_midterm_report(
            items,
            pre_rewrite_rows,
            detections,
            selection,
            {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "dtype": "bfloat16",
                "elapsed_seconds": time.monotonic() - started,
                "processes": 1,
            },
        )
        _save_row(args.out / "s27_midterm.json", midterm)
        print(json.dumps(midterm, indent=2), flush=True)
        if args.stop_after_midterm:
            _save_row(
                args.out / "s27_stop_after_midterm.json",
                {
                    "phase": "S27C_paused_after_midterm",
                    "reason": "Supplement 28 GPU insertion",
                    "metadata": midterm["metadata"],
                },
            )
            return 0

        jobs = _rewrite_jobs(items, detections)
        rewrite_path = args.out / "rewrites_private.jsonl"
        rewrites = _rewrites(model, tokenizer, jobs, rewrite_path)
        by_item = defaultdict(list)
        for row in rewrites.values():
            by_item[row["item_id"]].append(row)
        for item_index, item in enumerate(items):
            _generate_item(
                model,
                tokenizer,
                item,
                detections.get(item["item_id"], []),
                sorted(by_item[item["item_id"]], key=lambda row: row["update_index"]),
                y,
                theta2,
                eos,
                rows_dir,
                item_index,
                ["rewrite-auto"]
                if detections.get(item["item_id"])
                else [],
            )
        rows = _physical_rows(rows_dir)
        merged_path = args.out / "responses_private.jsonl"
        with merged_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
        report = build_report(
            items,
            rows,
            detections,
            list(rewrites.values()),
            selection,
            {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "dtype": "bfloat16",
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
                "processes": 1,
            },
        )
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
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--y-selection", type=Path, required=True)
    parser.add_argument("--headset", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-one-per-group", action="store_true")
    parser.add_argument("--stop-after-midterm", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
