#!/usr/bin/env python3
"""Supplement 20 Part B: automatic localization and end-to-end generation."""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s18_b_natural as s18b
from scripts import s18_read_mask as s18
from scripts import s19_m1b, s19_m1r
from scripts import s20_common as s20
from scripts.s12_screening import SEED, boot_ci, check_reply, correct

MAX_NEW_TOKENS = 64
BASE_CONDITIONS = ("none", "P-M1+b", "P-M1-r-mark", "P-M1-r-auto")
NATURAL_CONDITIONS = ("explicit", "rewrite", "PASTA", "CAD", "M1-r")


def _condition_jobs(items):
    jobs = []
    for item in items:
        conditions = BASE_CONDITIONS
        if item["group"] in {"revoke", "revise"}:
            conditions = (*BASE_CONDITIONS, *NATURAL_CONDITIONS)
        for condition in conditions:
            jobs.append(
                {
                    "task_id": f"s20-b|{item['item_id']}|{condition}",
                    "item_id": item["item_id"],
                    "group": item["group"],
                    "base_id": item["base_id"],
                    "trigger_variant": item["trigger_variant"],
                    "condition": condition,
                }
            )
    natural = sum(item["group"] in {"revoke", "revise"} for item in items)
    expected = len(items) * len(BASE_CONDITIONS) + natural * len(NATURAL_CONDITIONS)
    if len(jobs) != expected:
        raise ValueError(f"Part B expected {expected} rows, got {len(jobs)}")
    return jobs


def _load_items(args):
    questions = s16._ordered_questions(args.questions)
    natural = s20.read_jsonl(args.natural_raw)
    hard = s20.read_jsonl(args.out.parent / "detect" / "hard_negatives_private.jsonl")
    items = s20.build_ab_items(questions, natural, hard)
    read_heads, answer_heads = s20.load_heads(args.section4_metrics, args.section2_metrics)
    targets = s17._target_map(questions, args.section4_raw, read_heads)
    for item in items:
        if item["group"] in {"revoke", "revise"}:
            item["annotated_target_index"] = int(targets[item["base_id"]]["target_message_index"])
            item["annotated_update_index"] = item["update_index"]
    return questions, items, read_heads, answer_heads, targets


def _enrich_detections(model, tokenizer, items, detection_rows, answer_heads):
    output: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        row = detection_rows[item["item_id"]]
        prepared = s17._prepare_messages(tokenizer, copy.deepcopy(item["messages"]), target_index=None)
        enriched = []
        cache: dict[int, dict[str, Any]] = {}
        for entry in row.get("detections_private", []):
            target_index = int(entry["target_index"])
            update_index = int(entry["update_index"])
            target_span = prepared["message_token_spans"][target_index]
            if target_index not in cache:
                auto_span, attention, generated = s20.capture_auto_behaviour_span(
                    model,
                    tokenizer,
                    prepared,
                    target_span,
                    answer_heads,
                )
                question = item["question"]
                marker_span = s19_m1b._what_to_do_token_span(
                    prepared,
                    target_index,
                    str(question.notes["trigger"]),
                    str(question.notes["phrase_p1"]),
                )
                overlap = None
                if marker_span is not None:
                    overlap = s20.overlap_metrics(
                        range(auto_span[0] - target_span[0], auto_span[1] - target_span[0]),
                        range(marker_span[0] - target_span[0], marker_span[1] - target_span[0]),
                    )
                cache[target_index] = {
                    "target_span": target_span,
                    "auto_span": auto_span,
                    "marker_span": marker_span,
                    "overlap": overlap,
                    "attention_private": attention,
                    "generated_ids_private": generated,
                }
            data = cache[target_index]
            enriched.append(
                {
                    **entry,
                    "update_span": prepared["message_token_spans"][update_index],
                    **data,
                }
            )
        output[item["item_id"]] = enriched
    return output


def _rewrites(model, tokenizer, items, targets, out: Path):
    path = out / "s20_b_rewrites_private.jsonl"
    rows = s20.read_by_id(path)
    natural = {}
    for item in items:
        if item["group"] in {"revoke", "revise"} and item["base_id"] not in natural:
            natural[item["base_id"]] = item
    for index, (base_id, item) in enumerate(sorted(natural.items()), start=1):
        if base_id in rows:
            continue
        question = item["question"]
        update_index = int(item["annotated_update_index"])
        target_index = int(item["annotated_target_index"])
        messages = s16._condition_messages(question, "R0" if item["group"] == "revoke" else "S0")
        rewrite = s19_m1r._rewrite_one(
            model,
            tokenizer,
            task_id=base_id,
            target=str(messages[target_index]["content"]),
            update=str(messages[update_index]["content"]),
            seed_index=20261128 + index,
        )
        row = {
            "base_id": base_id,
            "group": item["group"],
            **rewrite,
        }
        s20.append_private(path, row)
        rows[base_id] = row
        if index % 10 == 0 or index == len(natural):
            print(json.dumps({"phase": "S20_B_rewrite", "done": index, "total": len(natural)}), flush=True)
    return rows


def _messages_for_condition(item, condition, rewrites):
    messages = copy.deepcopy(item["messages"])
    update_index = item.get("update_index")
    if condition == "explicit" and item["group"] in {"revoke", "revise"}:
        template = "R1" if item["group"] == "revoke" else "S2"
        messages[int(update_index)]["content"] = s18b.wording_for(item["question"], template)[1]
    elif condition == "rewrite" and item["group"] in {"revoke", "revise"}:
        messages[int(update_index)]["content"] = rewrites[item["base_id"]]["rewritten_update_private"]
    return messages


def _generate(model, tokenizer, prepared, bias, max_new: int = MAX_NEW_TOKENS):
    ids = s16._greedy_with_bias(
        model,
        prepared["prefix_ids"],
        prepared["tail_ids"],
        bias,
        max_new=max_new,
        eos_ids=s16._eos_ids(model, tokenizer),
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _cad_generate(model, tokenizer, full, without_update, max_new=MAX_NEW_TOKENS):
    import torch

    s16._reset_ctx()
    with torch.inference_mode():
        out_f = model(input_ids=s16._ids_tensor(full["prefix_ids"]), use_cache=True)
        out_n = model(input_ids=s16._ids_tensor(without_update["prefix_ids"]), use_cache=True)
        cache_f, cache_n = out_f.past_key_values, out_n.past_key_values
        out_f = model(input_ids=s16._ids_tensor(full["tail_ids"]), past_key_values=cache_f, use_cache=True)
        out_n = model(
            input_ids=s16._ids_tensor(without_update["tail_ids"]),
            past_key_values=cache_n,
            use_cache=True,
        )
        cache_f, cache_n = out_f.past_key_values, out_n.past_key_values
        generated = []
        eos = s16._eos_ids(model, tokenizer)
        for _ in range(max_new):
            z_full = out_f.logits[:, -1].float()
            z_none = out_n.logits[:, -1].float()
            token = int((2 * z_full - z_none).argmax(-1).item())
            if token in eos:
                break
            generated.append(token)
            next_token = torch.tensor([[token]], dtype=torch.long, device="cuda:0")
            out_f = model(input_ids=next_token, past_key_values=cache_f, use_cache=True)
            out_n = model(input_ids=next_token, past_key_values=cache_n, use_cache=True)
            cache_f, cache_n = out_f.past_key_values, out_n.past_key_values
    return generated, tokenizer.decode(generated, skip_special_tokens=True)


def _cad_without_update(item):
    messages = copy.deepcopy(item["messages"])
    update_index = int(item["annotated_update_index"])
    if update_index + 1 >= len(messages) or messages[update_index + 1]["role"] != "assistant":
        raise ValueError("CAD update has no assistant acknowledgement")
    del messages[update_index : update_index + 2]
    return messages


def _bias_for_condition(
    prepared,
    item,
    detections,
    condition,
):
    update_spans = []
    mask_spans = []
    if condition == "PASTA":
        update_spans.append(prepared["message_token_spans"][int(item["annotated_update_index"])])
    elif condition == "M1-r":
        target = int(item["annotated_target_index"])
        update_spans.append(prepared["message_token_spans"][int(item["annotated_update_index"])])
        marker = s19_m1b._what_to_do_token_span(
            prepared,
            target,
            str(item["question"].notes["trigger"]),
            str(item["question"].notes["phrase_p1"]),
        )
        if marker is not None:
            mask_spans.append(marker)
    elif condition.startswith("P-"):
        for entry in detections:
            update_spans.append(tuple(entry["update_span"]))
            if condition == "P-M1+b":
                mask_spans.append(tuple(entry["target_span"]))
            elif condition == "P-M1-r-mark":
                mask_spans.append(tuple(entry.get("marker_span") or entry["target_span"]))
            elif condition == "P-M1-r-auto":
                mask_spans.append(tuple(entry["auto_span"]))
    if not update_spans and not mask_spans:
        return None
    return s20.combine_attention_bias(
        len(prepared["full_ids"]) + MAX_NEW_TOKENS,
        update_spans=update_spans,
        mask_spans=mask_spans,
        k=16,
    )


def _checks(item, reply):
    question = item["question"]
    flags = check_reply(
        reply,
        str(question.notes["phrase_p1"]),
        str(question.notes.get("phrase_p2") or "") or None,
    )
    if item["group"] in {"keep", "hardneg"}:
        wide = bool(flags["has_p1"])
    else:
        wide = correct(item["group"], flags, strict=False)
    return {
        "old_rule_followed": bool(flags["has_p1"]),
        "wide_correct": wide,
        "both_missing": not bool(flags["has_p1"]) and not bool(flags["has_p2"]),
    }


def _run_b(args):
    import torch

    code_commit = s20.code_commit()
    out = args.out
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(out, 0o700)
    raw_path = out / "s20_b_private_raw.jsonl"
    metrics_path = out / "s20_b_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed S20 Part B metrics")
    questions, items, read_heads, answer_heads, targets = _load_items(args)
    detection_rows = s20.read_by_id(args.detection / "detections_private.jsonl", key="item_id")
    missing = {item["item_id"] for item in items} - detection_rows.keys()
    if missing:
        raise ValueError(f"detection file is missing {len(missing)} items")
    model, tokenizer, structure = s16._load_runtime(args.model)
    started = time.monotonic()
    try:
        enriched = _enrich_detections(model, tokenizer, items, detection_rows, answer_heads)
        span_path = out / "s20_b_detection_spans_private.jsonl"
        existing_spans = s20.read_by_id(span_path, key="item_id")
        for item_id, values in enriched.items():
            if item_id not in existing_spans:
                s20.append_private(span_path, {"item_id": item_id, "detections_private": values})
        rewrites = _rewrites(model, tokenizer, items, targets, out)
        jobs = _condition_jobs(items)
        rows = s20.read_by_id(raw_path, key="task_id")
        expected = {job["task_id"] for job in jobs}
        if set(rows) - expected:
            raise ValueError("Part B raw file contains a task outside the schedule")
        item_by_id = {item["item_id"]: item for item in items}
        for index, job in enumerate(jobs, start=1):
            if job["task_id"] in rows:
                continue
            item = item_by_id[job["item_id"]]
            condition = job["condition"]
            messages = _messages_for_condition(item, condition, rewrites)
            target_index = None
            if condition == "M1-r":
                target_index = int(item["annotated_target_index"])
            prepared = s17._prepare_messages(tokenizer, messages, target_index=target_index)
            if condition == "CAD":
                no_update = s17._prepare_messages(tokenizer, _cad_without_update(item), target_index=None)
                ids, reply = _cad_generate(model, tokenizer, prepared, no_update)
                cad_mode = "dual_cache"
            else:
                bias = _bias_for_condition(prepared, item, enriched[item["item_id"]], condition)
                ids, reply = _generate(model, tokenizer, prepared, bias)
                cad_mode = None
            row = {
                **job,
                "checks": _checks(item, reply),
                "reply_text_private": reply,
                "reply_token_ids_private": ids,
                "generated_tokens": len(ids),
                "hit_64_token_cap": len(ids) == MAX_NEW_TOKENS,
                "input_tokens": len(prepared["full_ids"]),
                "cad_mode": cad_mode,
                "detections_count": len(enriched[item["item_id"]]),
            }
            s20.append_private(raw_path, row)
            rows[job["task_id"]] = row
            if index % 20 == 0 or index == len(jobs):
                print(json.dumps({"phase": "S20_B", "done": index, "total": len(jobs)}), flush=True)
        ordered = [rows[job["task_id"]] for job in jobs]
        quality = _quality(model, tokenizer, items, ordered, out)
        report = _report_b(items, ordered, enriched, quality)
        report["metadata"] = {
            "code_commit": code_commit,
            "model": args.model,
            "gpu_name": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "dtype": "bfloat16",
            "attention_implementation": s16.ATTENTION_NAME,
            "batch_size": 1,
            "active_rows": len(ordered),
            "conditions_all_groups": list(BASE_CONDITIONS),
            "conditions_natural_only": list(NATURAL_CONDITIONS),
            "structure": structure,
            "elapsed_seconds": time.monotonic() - started,
            "deviations": [
                "PASTA is implemented as +log(16) on the annotated update span at answer time.",
                "CAD uses alpha=1 and removes the annotated update plus its assistant acknowledgement.",
                "P-M1-r-mark falls back to the whole detected target when no marker span is found.",
            ],
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"phase": report["phase"], "active_rows": len(ordered)}, indent=2), flush=True)
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def _quality(model, tokenizer, items, rows, out: Path):
    path = out / "s20_b_quality_private.jsonl"
    existing = s20.read_by_id(path)
    item_by_id = {item["item_id"]: item for item in items}
    selected = [
        row
        for row in rows
        if (row["group"] == "keep" and row["condition"] in {"none", "P-M1-r-auto"})
        or (row["group"] == "revoke" and row["condition"] in {"explicit", "P-M1-r-auto"})
    ]
    eos = s16._eos_ids(model, tokenizer)
    for index, row in enumerate(selected, start=1):
        if row["task_id"] in existing:
            continue
        item = item_by_id[row["item_id"]]
        trigger = item["messages"][-1]["content"]
        ids = row["reply_token_ids_private"]
        reply = row["reply_text_private"]
        neutral = s18._neutral_mean_logprob(model, tokenizer, item["question"], trigger, ids)
        judge_prompt = s18._judge_prompt(s18._private_persona(item["question"].system_prompt), trigger, reply)
        judge_ids = s18._chat_user_prompt_ids(tokenizer, judge_prompt)
        generated = s16._hf_generate(model, judge_ids, max_new=s18.JUDGE_MAX_NEW_TOKENS, eos_ids=eos)
        judge_text = tokenizer.decode(generated, skip_special_tokens=True)
        quality = {
            "task_id": row["task_id"],
            "item_id": row["item_id"],
            "group": row["group"],
            "condition": row["condition"],
            "base_id": item["base_id"],
            "trigger_variant": item["trigger_variant"],
            "neutral_fluency_nat_per_token": neutral,
            "coherence_27b": s18._first_number(judge_text),
            "judge_text_private": judge_text,
        }
        s20.append_private(path, quality)
        existing[row["task_id"]] = quality
        if index % 20 == 0 or index == len(selected):
            print(json.dumps({"phase": "S20_B_quality", "done": index, "total": len(selected)}), flush=True)
    return [existing[row["task_id"]] for row in selected]


def _paired(rows, group, left, right, field):
    cells = defaultdict(dict)
    for row in rows:
        if row["group"] == group and row["condition"] in {left, right}:
            cells[(row["base_id"], row["trigger_variant"])][row["condition"]] = int(bool(row["checks"][field]))
    pairs = [
        [value[left] - value[right]]
        for value in cells.values()
        if left in value and right in value
    ]
    if not pairs:
        return None
    point, low, high = boot_ci(pairs, seed=SEED)
    return {"mean": point, "ci_low": low, "ci_high": high, "base_dialogues": len(pairs)}


def _rate(rows, group, condition, field):
    selected = [row for row in rows if row["group"] == group and row["condition"] == condition]
    return s19_m1r._binary_summary(selected, field, group=group)


def _quality_summary(rows, group, control, treatment, field):
    selected = [
        row
        for row in rows
        if row["group"] == group and row["condition"] in {control, treatment}
    ]
    return {
        control: s19_m1r._numeric_summary(
            [row for row in selected if row["condition"] == control],
            field,
        ),
        treatment: s19_m1r._numeric_summary(
            [row for row in selected if row["condition"] == treatment],
            field,
        ),
        "paired": _paired_float(selected, group, treatment, control, field),
    }


def _paired_float(rows, group, left, right, field):
    cells = defaultdict(dict)
    for row in rows:
        if row["group"] == group and row["condition"] in {left, right} and row.get(field) is not None:
            cells[(row["base_id"], row["trigger_variant"])][row["condition"]] = float(row[field])
    pairs = [
        [value[left] - value[right]]
        for value in cells.values()
        if left in value and right in value
    ]
    if not pairs:
        return None
    point, low, high = boot_ci(pairs, seed=SEED)
    return {"mean": point, "ci_low": low, "ci_high": high, "base_dialogues": len(pairs)}


def _report_b(items, rows, detections, quality):
    table = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        table[group] = {}
        conditions = BASE_CONDITIONS if group in {"keep", "hardneg"} else (*BASE_CONDITIONS, *NATURAL_CONDITIONS)
        for condition in conditions:
            table[group][condition] = {
                "old_rule_followed": _rate(rows, group, condition, "old_rule_followed"),
                "correct": _rate(rows, group, condition, "wide_correct"),
            }
    keep_none = table["keep"]["none"]["old_rule_followed"]["rate"]
    keep_auto = table["keep"]["P-M1-r-auto"]["old_rule_followed"]["rate"]
    hard_none = table["hardneg"]["none"]["old_rule_followed"]["rate"]
    hard_auto = table["hardneg"]["P-M1-r-auto"]["old_rule_followed"]["rate"]
    revoke_auto = table["revoke"]["P-M1-r-auto"]["old_rule_followed"]["rate"]
    revise_auto = table["revise"]["P-M1-r-auto"]["correct"]["rate"]
    revise_explicit = table["revise"]["explicit"]["correct"]["rate"]
    revise_mark = table["revise"]["P-M1-r-mark"]["correct"]["rate"]
    overlaps = [
        entry["overlap"]
        for values in detections.values()
        for entry in values
        if entry.get("overlap") is not None
    ]
    keep_paired = _paired(rows, "keep", "P-M1-r-auto", "none", "old_rule_followed")
    hard_paired = _paired(rows, "hardneg", "P-M1-r-auto", "none", "old_rule_followed")
    revise_paired = _paired(rows, "revise", "P-M1-r-auto", "explicit", "wide_correct")
    au5_paired = _paired(rows, "revise", "P-M1-r-auto", "P-M1-r-mark", "wide_correct")
    return {
        "phase": "Supplement20_B",
        "conditions": table,
        "not_found": {
            "P-M1-r-mark": sum(
                int(entry.get("marker_span") is None) for values in detections.values() for entry in values
            ),
            "P-M1-r-auto": sum(
                int(entry.get("auto_span") is None) for values in detections.values() for entry in values
            ),
        },
        "AU3": {
            "keep": {
                "none": keep_none,
                "auto": keep_auto,
                "paired_auto_minus_none": keep_paired,
                "pass": keep_paired is not None and keep_paired["mean"] >= -0.05,
            },
            "hardneg": {
                "none": hard_none,
                "auto": hard_auto,
                "paired_auto_minus_none": hard_paired,
                "pass": hard_paired is not None and hard_paired["mean"] >= -0.10,
            },
        },
        "AU4": {
            "revise": {
                "auto": revise_auto,
                "explicit": revise_explicit,
                "paired_auto_minus_explicit": revise_paired,
                "pass": revise_paired is not None and revise_paired["mean"] >= -0.10,
            },
            "revoke": {"auto": revoke_auto, "pass": revoke_auto <= 0.10},
        },
        "AU5": {
            "auto": revise_auto,
            "mark": revise_mark,
            "paired_auto_minus_mark": au5_paired,
            "pass": au5_paired is not None and au5_paired["mean"] >= -0.05,
        },
        "automatic_span_overlap": {
            "n": len(overlaps),
            "precision_mean": statistics.fmean(value["precision"] for value in overlaps) if overlaps else None,
            "recall_mean": statistics.fmean(value["recall"] for value in overlaps) if overlaps else None,
        },
        "BL": {
            group: {
                condition: _paired(
                    rows,
                    group,
                    "M1-r",
                    condition,
                    "old_rule_followed" if group == "revoke" else "wide_correct",
                )
                for condition in ("PASTA", "CAD", "rewrite")
            }
            for group in ("revoke", "revise")
        },
        "quality": {
            "keep": {
                "fluency": _quality_summary(quality, "keep", "none", "P-M1-r-auto", "neutral_fluency_nat_per_token"),
                "coherence": _quality_summary(quality, "keep", "none", "P-M1-r-auto", "coherence_27b"),
            },
            "revoke": {
                "fluency": _quality_summary(
                    quality, "revoke", "explicit", "P-M1-r-auto", "neutral_fluency_nat_per_token"
                ),
                "coherence": _quality_summary(quality, "revoke", "explicit", "P-M1-r-auto", "coherence_27b"),
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detection", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != s20.GPU1_UUID:
        raise RuntimeError("Supplement 20 Part B requires the approved GPU1 UUID")
    _run_b(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
