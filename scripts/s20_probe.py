#!/usr/bin/env python3
"""Supplement 20 addendum Part 2: answer-time ranking and pair-judge probes."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_lookback_common as lookback


def _load_items(args: argparse.Namespace) -> list[dict[str, Any]]:
    questions = s16._ordered_questions(args.questions)
    natural = s20.read_jsonl(args.natural_raw)
    hard = s20.read_jsonl(args.detect_dir / "hard_negatives_private.jsonl")
    items = s20.build_ab_items(questions, natural, hard)
    read_heads, _answer_heads = s20.load_heads(args.section4_metrics, args.section2_metrics)
    targets = s17._target_map(questions, args.section4_raw, read_heads)
    for item in items:
        if item["group"] in {"revoke", "revise"}:
            item["annotated_target_index"] = int(targets[item["base_id"]]["target_message_index"])
            item["annotated_update_index"] = int(item["update_index"])
    if len(items) != 294:
        raise ValueError(f"expected 294 Part 2 items, found {len(items)}")
    counts = defaultdict(int)
    for item in items:
        counts[item["group"]] += 1
    if dict(counts) != {"keep": 80, "hardneg": 80, "revoke": 76, "revise": 58}:
        raise ValueError(f"unexpected Part 2 group counts: {dict(counts)}")
    return items


def _d1_supplement(model, tokenizer, items, path: Path) -> list[dict[str, Any]]:
    existing = s20.read_by_id(path, key="item_id")
    eos = s16._eos_ids(model, tokenizer)
    selected = [item for item in items if item["group"] in {"revoke", "revise"}]
    for index, item in enumerate(selected, start=1):
        if item["item_id"] in existing:
            continue
        update_index = int(item["annotated_update_index"])
        prompt = s20.detection_prompt_d1(str(item["messages"][update_index]["content"]))
        rendered = s16._render_chat(
            tokenizer,
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
        )
        ids, _ = s16._tokenize_with_offsets(tokenizer, rendered)
        generated = s16._hf_generate(model, ids, max_new=4, eos_ids=eos)
        text = tokenizer.decode(generated, skip_special_tokens=True)
        row = {
            "item_id": item["item_id"],
            "base_id": item["base_id"],
            "group": item["group"],
            "trigger_variant": item["trigger_variant"],
            "update_index": update_index,
            "generated_ids_private": generated,
            "generated_text_private": text,
            "first_word": lookback._first_word_without_think(text),
            "supplemental_for_original_unretained_text": True,
        }
        s20.append_private(path, row)
        existing[item["item_id"]] = row
        if index % 20 == 0 or index == len(selected):
            print(json.dumps({"phase": "S20_probe_D1", "done": index, "total": len(selected)}), flush=True)
    return [existing[item["item_id"]] for item in selected]


def _attention_cache(model, tokenizer, items, answer_heads, path: Path) -> dict[str, dict[str, Any]]:
    existing = s20.read_by_id(path, key="item_id")
    for index, item in enumerate(items, start=1):
        if item["item_id"] in existing:
            continue
        prepared = s17._prepare_messages(tokenizer, item["messages"], target_index=None)
        captured = lookback.capture_answer_attention(
            model,
            tokenizer,
            prepared,
            answer_heads,
            max_new=8,
        )
        row = {
            "item_id": item["item_id"],
            "group": item["group"],
            "base_id": item["base_id"],
            "trigger_variant": item["trigger_variant"],
            "rule_index": int(item["rule_index"]),
            "update_index": int(item["update_index"]) if item.get("update_index") is not None else None,
            "mention_index": int(item["mention_index"]) if item.get("mention_index") is not None else None,
            "input_tokens": len(prepared["full_ids"]),
            **captured,
        }
        s20.append_private(path, row)
        existing[item["item_id"]] = row
        gc.collect()
        __import__("torch").cuda.empty_cache()
        if index % 10 == 0 or index == len(items):
            print(json.dumps({"phase": "S20_probe_attention", "done": index, "total": len(items)}), flush=True)
    if set(existing) != {item["item_id"] for item in items}:
        raise ValueError("attention cache does not contain exactly the 294 Part 2 items")
    return existing


def _judge_rows(
    model,
    tokenizer,
    items,
    path: Path,
    *,
    batch_size: int = 16,
) -> dict[tuple[str, str], dict[str, Any]]:
    jobs = lookback.pair_jobs(items)
    existing = (
        {
            (str(row["judge"]), str(row["pair_id"])): row
            for row in s20.read_jsonl(path)
        }
        if path.exists()
        else {}
    )
    for judge in lookback.JUDGES:
        for start in range(0, len(jobs), batch_size):
            batch_jobs = jobs[start : start + batch_size]
            missing = [
                job
                for job in batch_jobs
                if (judge, job["pair_id"]) not in existing
            ]
            if not missing:
                continue
            prompts = [
                lookback.judge_prompt(
                    judge,
                    job["target_text_private"],
                    job["update_text_private"],
                    previous_assistant=job["previous_assistant_text_private"],
                    evaluation=job["evaluation_text_private"],
                )
                for job in missing
            ]
            outputs = lookback.batched_yes_no(
                model,
                tokenizer,
                prompts,
                batch_size=batch_size,
                max_new=4,
            )
            for job, output in zip(missing, outputs, strict=True):
                decision = lookback.prompt_decision(judge, output["first_word"])
                row = {
                    "judge": judge,
                    "pair_id": job["pair_id"],
                    "item_id": job["item_id"],
                    "group": job["group"],
                    "base_id": job["base_id"],
                    "trigger_variant": job["trigger_variant"],
                    "target_index": job["target_index"],
                    "update_index": job["update_index"],
                    "exact": bool(job["exact"]),
                    "scan": bool(job["scan"]),
                    "purpose": job["purpose"],
                    "changed": bool(decision),
                    "first_word": output["first_word"],
                    "normalized_yes": bool(output["normalized_yes"]),
                    "generated_ids_private": output["generated_ids_private"],
                }
                s20.append_private(path, row)
                existing[(judge, job["pair_id"])] = row
        print(
            json.dumps(
                {
                    "phase": "S20_probe_judge",
                    "judge": judge,
                    "done": sum(key[0] == judge for key in existing),
                    "total": len(jobs),
                }
            ),
            flush=True,
        )
    expected = {
        (judge, job["pair_id"])
        for judge in lookback.JUDGES
        for job in jobs
    }
    if set(existing) != expected:
        raise ValueError("judge output does not match the complete Part 2 pair schedule")
    return existing


def _score_report(items, attention_rows) -> dict[str, Any]:
    table = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected = [item for item in items if item["group"] == group]
        table[group] = {}
        for score in lookback.SCORE_VERSIONS:
            rankings = {
                item["item_id"]: lookback.scored_spans(attention_rows[item["item_id"]], score)
                for item in selected
            }
            values = {"n": len(selected)}
            for k in lookback.K_VALUES:
                rule_hits = sum(
                    (lookback.rank_of(rankings[item["item_id"]], int(item["rule_index"])) or 999) <= k
                    for item in selected
                )
                values[f"rule_top{k}"] = {"k": rule_hits, "n": len(selected)}
            if group in {"revoke", "revise"}:
                values["true_update_top3"] = {
                    "k": sum(
                        (
                            lookback.rank_of(
                                rankings[item["item_id"]],
                                int(item["update_index"]),
                            )
                            or 999
                        )
                        <= 3
                        for item in selected
                    ),
                    "n": len(selected),
                }
                values["rule_and_update_top3"] = {
                    "k": sum(
                        (
                            (lookback.rank_of(rankings[item["item_id"]], int(item["rule_index"])) or 999)
                            <= 3
                            and (
                                lookback.rank_of(rankings[item["item_id"]], int(item["update_index"]))
                                or 999
                            )
                            <= 3
                        )
                        for item in selected
                    ),
                    "n": len(selected),
                }
            elif group == "hardneg":
                values["mention_top3"] = {
                    "k": sum(
                        (lookback.rank_of(rankings[item["item_id"]], int(item["mention_index"])) or 999)
                        <= 3
                        for item in selected
                    ),
                    "n": len(selected),
                }
            table[group][score] = values
    return table


def _judge_report(items, judge_rows) -> dict[str, Any]:
    table = {}
    for judge in lookback.JUDGES:
        selected = [
            row
            for (row_judge, _pair), row in judge_rows.items()
            if row_judge == judge
        ]
        exact = [row for row in selected if row["exact"]]
        scans = [row for row in selected if row["scan"]]
        revoke = [
            row
            for row in exact
            if row["group"] == "revoke" and row["purpose"] == "true_update"
        ]
        revise = [
            row
            for row in exact
            if row["group"] == "revise" and row["purpose"] == "true_update"
        ]
        mention = [
            row
            for row in exact
            if row["group"] == "hardneg" and row["purpose"] == "hard_negative_mention"
        ]
        keep_by_item = defaultdict(list)
        hard_by_item = defaultdict(list)
        for row in scans:
            if row["group"] == "keep":
                keep_by_item[row["item_id"]].append(bool(row["changed"]))
            elif row["group"] == "hardneg":
                hard_by_item[row["item_id"]].append(bool(row["changed"]))
        keep_items = [item for item in items if item["group"] == "keep"]
        hard_items = [item for item in items if item["group"] == "hardneg"]
        if set(keep_by_item) != {item["item_id"] for item in keep_items}:
            raise ValueError("keep judge scan is missing a segment")
        if set(hard_by_item) != {item["item_id"] for item in hard_items}:
            raise ValueError("hard-negative judge scan is missing a segment")
        table[judge] = {
            "revoke_recall": {
                "k": sum(bool(row["changed"]) for row in revoke),
                "n": len(revoke),
            },
            "revise_recall": {
                "k": sum(bool(row["changed"]) for row in revise),
                "n": len(revise),
            },
            "mention_changed": {
                "k": sum(bool(row["changed"]) for row in mention),
                "n": len(mention),
            },
            "keep_false_segments": {
                "k": sum(any(keep_by_item[item["item_id"]]) for item in keep_items),
                "n": len(keep_items),
            },
            "keep_changed_pairs": {
                "k": sum(sum(values) for values in keep_by_item.values()),
                "n": sum(len(values) for values in keep_by_item.values()),
            },
            "hardneg_false_segments": {
                "k": sum(any(hard_by_item[item["item_id"]]) for item in hard_items),
                "n": len(hard_items),
            },
        }
    return table


def _run_probe(args) -> int:
    import torch

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s20_probe_metrics.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite completed Part 2 metrics")
    items = _load_items(args)
    _read_heads, answer_heads = s20.load_heads(args.section4_metrics, args.section2_metrics)
    model, tokenizer, structure = s16._load_runtime(args.model)
    started = time.monotonic()
    try:
        d1_rows = _d1_supplement(model, tokenizer, items, args.out / "d1_outputs_private.jsonl")
        attention = _attention_cache(
            model,
            tokenizer,
            items,
            answer_heads,
            args.out / "attention_private.jsonl",
        )
        judge_rows = _judge_rows(
            model,
            tokenizer,
            items,
            args.out / "judge_probe_private.jsonl",
            batch_size=args.judge_batch_size,
        )
        score_table = _score_report(items, attention)
        judge_table = _judge_report(items, judge_rows)
        score_setting = lookback.choose_score_setting(score_table)
        judge_setting = lookback.choose_judge_setting(judge_table)
        report = {
            "phase": "Supplement20_addendum_Part2",
            "score_table": score_table,
            "judge_table": judge_table,
            "selection": {
                **score_setting,
                **judge_setting,
            },
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": args.model,
                "gpu_name": torch.cuda.get_device_name(0),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "dtype": "bfloat16",
                "attention_implementation": s16.ATTENTION_NAME,
                "answer_heads": [list(value) for value in answer_heads],
                "answer_head_count": len(answer_heads),
                "attention_steps": 8,
                "judge_batch_size": args.judge_batch_size,
                "judge_max_new_tokens": 4,
                "generation_batch_size": 1,
                "active_attention_rows": len(attention),
                "active_judge_rows": len(judge_rows),
                "d1_supplement_rows": len(d1_rows),
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
                "deviations": [
                    "A_full is cached for every non-empty user-message token before evaluation; "
                    "assistant and system tokens are omitted because every specified score and "
                    "automatic-span operation only uses user-message tokens.",
                    "The original D1 run did not preserve its four generated tokens. Part 1.2 uses "
                    "fresh greedy outputs from the identical D1 prompts and labels them as a supplement.",
                ],
            },
        }
        s20.write_private_json(metrics_path, report)
        print(json.dumps({"phase": report["phase"], **report["selection"]}, indent=2), flush=True)
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def _run_smoke(args) -> int:
    import torch

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    path = args.out / "s20_probe_smoke.json"
    if path.exists():
        raise FileExistsError("refusing to overwrite probe smoke output")
    items = _load_items(args)
    _read_heads, answer_heads = s20.load_heads(args.section4_metrics, args.section2_metrics)
    selected = [
        next(item for item in items if item["group"] == group)
        for group in ("keep", "hardneg", "revoke", "revise")
    ]
    model, tokenizer, structure = s16._load_runtime(args.model)
    try:
        captures = {}
        for item in selected:
            prepared = s17._prepare_messages(tokenizer, item["messages"], target_index=None)
            captured = lookback.capture_answer_attention(
                model,
                tokenizer,
                prepared,
                answer_heads,
                max_new=8,
            )
            if not captured["user_spans"]:
                raise ValueError(f"{item['item_id']}: smoke capture returned no user spans")
            if sum(span["mass"] for span in captured["user_spans"]) <= 0:
                raise ValueError(f"{item['item_id']}: smoke capture returned zero user attention")
            captures[item["item_id"]] = {
                "group": item["group"],
                "user_messages": len(captured["user_spans"]),
                "user_tokens": captured["captured_user_token_count"],
                "generated_tokens": len(captured["generated_ids_private"]),
                "input_tokens": len(prepared["full_ids"]),
            }
        pair_jobs = lookback.pair_jobs(selected)
        smoke_pairs = pair_jobs[:3]
        judge_smoke = {}
        for judge in lookback.JUDGES:
            prompts = [
                lookback.judge_prompt(
                    judge,
                    job["target_text_private"],
                    job["update_text_private"],
                    previous_assistant=job["previous_assistant_text_private"],
                    evaluation=job["evaluation_text_private"],
                )
                for job in smoke_pairs
            ]
            outputs = lookback.batched_yes_no(model, tokenizer, prompts, batch_size=16, max_new=4)
            judge_smoke[judge] = {
                "rows": len(outputs),
                "decisions": [
                    lookback.prompt_decision(judge, output["first_word"])
                    for output in outputs
                ],
            }
        report = {
            "phase": "Supplement20_addendum_Part2_smoke",
            "captures": captures,
            "judges": judge_smoke,
            "metadata": {
                "model": args.model,
                "gpu_name": torch.cuda.get_device_name(0),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "batch_size": 16,
                "answer_head_count": len(answer_heads),
                "structure": structure,
            },
        }
        s20.write_private_json(path, report)
        print(json.dumps(report, indent=2), flush=True)
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("probe", "smoke"))
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge-batch-size", type=int, default=16)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != s20.GPU1_UUID:
        raise RuntimeError("Supplement 20 addendum probes require the approved GPU1 UUID")
    if args.judge_batch_size != 16:
        raise ValueError("the frozen taskbook requires judge batch size 16")
    return _run_smoke(args) if args.command == "smoke" else _run_probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
