#!/usr/bin/env python3
"""Supplement 31 Section 3: choose the version-substitution setting."""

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
from scripts import s20_common as s20
from scripts import (
    s21_core,
    s26_detect38,
    s29_local_runs,
    s29_methods,
    s30_final,
    s31_version,
)
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto
from scripts.s22_chain_filter import chain_filter
from seahaze.persistence import question_from_dict

GROUPS = ("keep", "hardneg", "revoke", "revise")
THRESHOLD = -2.0
S_HI = 0.625
ROUND1 = ("none", "CICM-extended-auto", "VS-inf", "VS-e4", "VS-e2", "VS-graded")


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


def _load_items(path: Path):
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        item["question"] = question_from_dict(item["question"])
        if item["group"] in {"revoke", "revise"}:
            item["annotated_update_index"] = int(item["update_index"])
        items.append(item)
    return items


def _scores(path: Path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[
            (
                row["item_id"],
                int(row["target_index"]),
                int(row["update_index"]),
            )
        ] = row
    return rows


def _detections(items, profiles, scores, out: Path):
    candidates = defaultdict(set)
    score_by_key = {}
    rank_by_key = {}
    for item in items:
        for update in item["scan_indices"]:
            for rank, row in enumerate(
                s26_detect38._rank(
                    profiles[item["item_id"]], "all", int(update)
                )[:2],
                start=1,
            ):
                key = (
                    item["item_id"],
                    int(row["message_index"]),
                    int(update),
                )
                score = scores.get(key)
                if score is None:
                    continue
                score_by_key[key] = float(score["s"])
                rank_by_key[key] = rank
                if float(score["s"]) > THRESHOLD:
                    candidates[item["item_id"]].add((key[1], key[2]))
    kept = {
        item["item_id"]: set(chain_filter(candidates.get(item["item_id"], set())))
        for item in items
    }
    return kept, score_by_key, rank_by_key


def _enrich_spans(
    model,
    tokenizer,
    items,
    detections,
    answer_heads,
    path: Path,
    cached_spans: Path | None = None,
):
    payload = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {"spans": {}}
    )
    if cached_spans is not None:
        source = json.loads(cached_spans.read_text(encoding="utf-8"))
        for item_id, targets in source.get("spans", {}).items():
            current = payload["spans"].setdefault(item_id, {})
            for target, value in targets.items():
                current.setdefault(target, value)
    for index, item in enumerate(items, start=1):
        targets = sorted(
            {target for target, _update in detections[item["item_id"]]}
        )
        item_spans = payload["spans"].setdefault(item["item_id"], {})
        prepared = None
        for target in targets:
            if str(target) in item_spans:
                continue
            if prepared is None:
                prepared = s20_final_prepare(tokenizer, item)
            absolute, _attention, generated = s26_detect38._capture_auto_full(
                model,
                tokenizer,
                prepared,
                tuple(prepared["message_token_spans"][target]),
                answer_heads,
                max_new=8,
            )
            item_spans[str(target)] = {
                "span": list(absolute),
                "generated_tokens": len(generated),
            }
            _save(path, payload)
        if index % 25 == 0 or index == len(items):
            print(
                json.dumps(
                    {"phase": "S31_select_auto_span", "done": index, "total": len(items)}
                ),
                flush=True,
            )
    return payload


def s20_final_prepare(tokenizer, item):
    from scripts import s17_target_interventions as s17

    return s17._prepare_messages(
        tokenizer,
        item["messages"],
        target_index=None,
        preserve_thinking=False,
    )


def _entries(detections, spans, scores, ranks, item_id):
    output = []
    for target, update in sorted(detections[item_id]):
        key = (item_id, target, update)
        output.append(
            {
                "target_index": target,
                "update_index": update,
                "s": scores[key],
                "rank": ranks[key],
                "auto_span": spans["spans"][item_id][str(target)]["span"],
            }
        )
    return output


def _ratios(condition, rules, entries):
    if condition == "VS-inf":
        return [math.inf for _rule in rules]
    if condition == "VS-e4":
        return [math.exp(4) for _rule in rules]
    if condition == "VS-e2":
        return [math.exp(2) for _rule in rules]
    if condition == "VS-graded":
        return [
            math.inf
            if next(
                float(entry["s"])
                for entry in entries
                if int(entry["target_index"]) == int(rule["rule_index"])
                and int(entry["update_index"]) == int(rule["update_index"])
            )
            >= S_HI
            else math.exp(2)
            for rule in rules
        ]
    raise ValueError(condition)


def _attention_summary(record):
    if not record:
        return None
    values = []
    for layer in record.values():
        for key in (
            "old_before",
            "new_before",
            "other_before",
            "old_after",
            "new_after",
            "other_after",
        ):
            values.extend(layer.get(key, []))
    if not values:
        return None
    before = [
        statistics.fmean(layer.get(key, [0.0]))
        for layer in record.values()
        for key in ("old_before", "new_before", "other_before")
    ]
    return {
        "old_before": statistics.fmean(
            layer["old_before"] for layer in record.values()
        ),
        "new_before": statistics.fmean(
            layer["new_before"] for layer in record.values()
        ),
        "other_before": statistics.fmean(
            layer["other_before"] for layer in record.values()
        ),
        "old_after": statistics.fmean(
            layer["old_after"] for layer in record.values()
        ),
        "new_after": statistics.fmean(
            layer["new_after"] for layer in record.values()
        ),
        "other_after": statistics.fmean(
            layer["other_after"] for layer in record.values()
        ),
        "n": len(before),
    }


def _generate_condition(
    *,
    model,
    tokenizer,
    item,
    condition,
    entries,
    eos,
    base,
    base_cache,
    cicm_store,
    full_layers,
):
    rules = auto._rules(base, entries) if entries else []
    if condition == "none":
        ids, reply = s30_final._run_link(
            model, tokenizer, base, base_cache, eos, None, []
        )
        return s30_final._row(item, condition, ids, reply), None
    if condition == "CICM-extended-auto":
        record = {}
        bias = s29_methods._cicm_bias(
            prepared=base,
            rules=rules,
            logit_store=cicm_store,
            multiplier=8,
            selected_heads={
                layer: set(range(s29_methods.HEADS_PER_LAYER))
                for layer in full_layers
            },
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
                last_only=False,
            )
        finally:
            s16.CTX.update(sub_record=None, probe_links=None)
        return s30_final._row(item, condition, ids, reply), record
    ratios = _ratios(condition, rules, entries)
    links = s31_version.substitution_links(rules, ratios)
    record = {}
    ids, reply = s31_version.generate_with_version(
        model,
        tokenizer,
        base_cache,
        base,
        links,
        g=1,
        max_new=auto.MAX_NEW,
        eos=eos,
        record=record,
    )
    return s30_final._row(item, condition, ids, reply), record


def _summary(rows, items, condition):
    return s29_local_runs._summary(
        [row for row in rows if row["condition"] == condition],
        items,
        condition,
        fallback_rows=[row for row in rows if row["condition"] == "none"],
    )


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S31 selection requires CUDA_VISIBLE_DEVICES=1")
    items = _load_items(args.items)
    profiles = {
        item["item_id"]: json.loads(
            (
                args.profiles
                / f"{item['item_id'].replace('|', '_')}.json"
            ).read_text(encoding="utf-8")
        )
        for item in items
    }
    scores = _scores(args.scores)
    detections, score_by_key, rank_by_key = _detections(
        items, profiles, scores, args.out
    )
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    _read_heads, answer_heads = s20.load_heads(
        args.section4_metrics, args.section2_metrics
    )
    spans = _enrich_spans(
        model,
        tokenizer,
        items,
        detections,
        answer_heads,
        args.out / "auto_spans.json",
        args.auto_spans,
    )
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    attention = defaultdict(list)
    try:
        for index, item in enumerate(items, start=1):
            entries = _entries(
                detections,
                spans,
                score_by_key,
                rank_by_key,
                item["item_id"],
            )
            conditions = ["none", "CICM-extended-auto"]
            conditions.extend(
                condition
                for condition in ROUND1
                if condition not in {"none", "CICM-extended-auto"}
            )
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
            cicm_store = None
            if entries and "CICM-extended-auto" in pending:
                cicm_store = s29_methods._capture_logit_store(
                    model,
                    base,
                    s29_methods._capture_spans(
                        base, auto._rules(base, entries)
                    ),
                    prefix_cache=base_cache,
                )
            for condition in conditions:
                path = rows_dir / f"{index - 1:03d}_{auto._safe(condition)}.json"
                if path.exists():
                    continue
                if condition not in {"none", "CICM-extended-auto"} and not entries:
                    source = json.loads(
                        (
                            rows_dir
                            / f"{index - 1:03d}_{auto._safe('none')}.json"
                        ).read_text(encoding="utf-8")
                    ) if (
                        rows_dir
                        / f"{index - 1:03d}_{auto._safe('none')}.json"
                    ).exists() else None
                    if source is None:
                        source, _record = _generate_condition(
                            model=model,
                            tokenizer=tokenizer,
                            item=item,
                            condition="none",
                            entries=entries,
                            eos=eos,
                            base=base,
                            base_cache=base_cache,
                            cicm_store=None,
                            full_layers=full_layers,
                        )
                        _save(
                            rows_dir
                            / f"{index - 1:03d}_{auto._safe('none')}.json",
                            source,
                        )
                    row = s30_final._fallback(source, condition)
                    record = None
                else:
                    row, record = _generate_condition(
                        model=model,
                        tokenizer=tokenizer,
                        item=item,
                        condition=condition,
                        entries=entries,
                        eos=eos,
                        base=base,
                        base_cache=base_cache,
                        cicm_store=cicm_store,
                        full_layers=full_layers,
                    )
                _save(path, row)
                if record is not None:
                    summary = _attention_summary(record)
                    if summary is not None:
                        attention[condition].append(summary)
            del base_cache, base, cicm_store
            if index % 10 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "S31_select_round1",
                            "completed_items": index,
                            "total_items": len(items),
                        }
                    ),
                    flush=True,
                )
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        none = _summary(rows, items, "none")
        settings = {
            condition: _summary(rows, items, condition)
            for condition in ROUND1
            if condition != "none"
        }
        complexity = {
            "VS-inf": (0, 0),
            "VS-e4": (0, 1),
            "VS-e2": (0, 2),
            "VS-graded": (1, 0),
            "CICM-extended-auto": (2, 0),
        }
        first = s31_version.selection_report(
            settings, none, complexity
        )
        r_star = first["selected"]
        second_results = {}
        for g in (2, 4):
            condition = f"{r_star}-g{g}"
            for index, item in enumerate(items, start=1):
                path = (
                    rows_dir
                    / f"{index - 1:03d}_{auto._safe(condition)}.json"
                )
                if path.exists():
                    continue
                entries = _entries(
                    detections,
                    spans,
                    score_by_key,
                    rank_by_key,
                    item["item_id"],
                )
                base = s20_final_prepare(tokenizer, item)
                base_cache = s29_methods._build_normal_prefix_cache(
                    model, base["prefix_ids"]
                )
                if not entries:
                    source = json.loads(
                        (
                            rows_dir
                            / f"{index - 1:03d}_{auto._safe('none')}.json"
                        ).read_text(encoding="utf-8")
                    )
                    row = s30_final._fallback(source, condition)
                else:
                    rules = auto._rules(base, entries)
                    ratios = _ratios(r_star, rules, entries)
                    links = s31_version.substitution_links(rules, ratios)
                    record = {}
                    ids, reply = s31_version.generate_with_version(
                        model,
                        tokenizer,
                        base_cache,
                        base,
                        links,
                        g=g,
                        max_new=auto.MAX_NEW,
                        eos=eos,
                        record=record,
                    )
                    row = s30_final._row(item, condition, ids, reply)
                    summary = _attention_summary(record)
                    if summary is not None:
                        attention[condition].append(summary)
                _save(path, row)
                del base_cache, base
                if index % 25 == 0 or index == len(items):
                    print(
                        json.dumps(
                            {
                                "phase": "S31_select_round2",
                                "condition": condition,
                                "completed_items": index,
                                "total_items": len(items),
                            }
                        ),
                        flush=True,
                    )
            rows = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(rows_dir.glob("*.json"))
            ]
            second_results[condition] = _summary(rows, items, condition)
        all_settings = {
            **settings,
            **second_results,
        }
        all_complexity = {
            **complexity,
            f"{r_star}-g2": (complexity[r_star][0], complexity[r_star][1] + 1),
            f"{r_star}-g4": (complexity[r_star][0], complexity[r_star][1] + 2),
        }
        selected = s31_version.selection_report(
            all_settings, none, all_complexity
        )
        report = {
            "phase": "S31_selection",
            "detection": {
                "method": "D-1",
                "threshold": THRESHOLD,
                "detections": sum(len(values) for values in detections.values()),
            },
            "none": none,
            "round1": first,
            "round2_r_star": r_star,
            "round2": second_results,
            "selection": selected,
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
                "elapsed_seconds": time.monotonic() - started,
                "physical_rows": len(rows),
                "structure": structure,
                "processes": 1,
            },
        }
        _save(args.out / "s31_selection_metrics.json", report)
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
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--auto-spans", type=Path)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
