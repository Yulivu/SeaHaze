#!/usr/bin/env python3
"""Supplement 21 Section 5 smoke-test worker and orchestrator."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_run, s21_core

MAX_NEW = 48
SMOKE_CONDITIONS = ("explicit", "M1-r")


def _selected_items(args):
    questions = s16._ordered_questions(args.questions)
    natural = s20.read_jsonl(args.natural_raw)
    hard = s20.read_jsonl(args.detect_dir / "hard_negatives_private.jsonl")
    all_items = s20.build_ab_items(questions, natural, hard)
    read_heads, _ = s20.load_heads(args.section4_metrics, args.section2_metrics)
    targets = s17._target_map(questions, args.section4_raw, read_heads)
    for item in all_items:
        if item["group"] in {"revoke", "revise"}:
            item["annotated_target_index"] = int(targets[item["base_id"]]["target_message_index"])
            item["annotated_update_index"] = int(item["update_index"])
    items = []
    for group in ("revoke", "revise"):
        bases = sorted({item["base_id"] for item in all_items if item["group"] == group})[:10]
        items.extend(
            sorted(
                (item for item in all_items if item["group"] == group and item["base_id"] in bases),
                key=lambda item: (item["base_id"], item["trigger_variant"]),
            )
        )
    if len(items) != 40:
        raise ValueError(f"expected 40 smoke items, got {len(items)}")
    return items


def _load_runtime(model_path: Path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    name = s21_core.register_attention()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation=name,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    model.to("cuda:0")
    structure = s16.inspect_structure(model)
    structure["transformers_version"] = transformers.__version__
    structure["torch_version"] = torch.__version__
    if torch.cuda.device_count() != 1:
        raise RuntimeError("smoke worker must see exactly one GPU")
    return model, tokenizer, structure


def _messages(item, condition):
    messages = copy.deepcopy(item["messages"])
    if condition == "explicit":
        template = "R1" if item["group"] == "revoke" else "S2"
        messages[int(item["annotated_update_index"])]["content"] = s18_wording(item, template)
    return messages


def s18_wording(item, template):
    from scripts import s18_b_natural as s18b

    return s18b.wording_for(item["question"], template)[1]


def _prepare(tokenizer, item, condition):
    messages = _messages(item, condition)
    target = int(item["annotated_target_index"]) if condition == "M1-r" else None
    return s17._prepare_messages(tokenizer, messages, target_index=target)


def _bias(item, prepared, condition):
    if condition != "M1-r":
        return None
    return s20_run._bias_for_condition(prepared, item, [], "M1-r")


def _run_worker(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("smoke worker CUDA_VISIBLE_DEVICES must be 1")
    items = _selected_items(args)
    assigned = [item for index, item in enumerate(items) if index % args.num_workers == args.worker_id]
    out_path = args.out / f"worker-{args.worker_id}.jsonl"
    model, tokenizer, structure = _load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    prefix_cache = {}
    generated_count = 0
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    try:
        for item in assigned:
            for condition in SMOKE_CONDITIONS:
                prepared = _prepare(tokenizer, item, condition)
                prefix_hash = hashlib.sha256(
                    b" ".join(str(value).encode() for value in prepared["prefix_ids"])
                ).hexdigest()
                bias = _bias(item, prepared, condition)
                if args.explicit_attention:
                    if args.prefix_share and prefix_hash in prefix_cache:
                        base_cache = prefix_cache[prefix_hash]
                    else:
                        base_cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                        if args.prefix_share:
                            prefix_cache[prefix_hash] = base_cache
                    ids, _first = s21_core.run_condition(
                        model,
                        base_cache,
                        prepared["tail_ids"],
                        bias,
                        [],
                        MAX_NEW,
                        eos,
                    )
                else:
                    if args.prefix_share:
                        if prefix_hash not in prefix_cache:
                            prefix_cache[prefix_hash] = s21_core.read_prefix(
                                model,
                                prepared["prefix_ids"],
                            )
                        ids = s21_core.greedy_from_cache(
                            model,
                            prefix_cache[prefix_hash],
                            prepared["tail_ids"],
                            bias,
                            MAX_NEW,
                            eos,
                        )
                    else:
                        ids = s16._greedy_with_bias(
                            model,
                            prepared["prefix_ids"],
                            prepared["tail_ids"],
                            bias,
                            max_new=MAX_NEW,
                            eos_ids=eos,
                        )
                reply = tokenizer.decode(ids, skip_special_tokens=True)
                rows.append(
                    {
                        "item_id": item["item_id"],
                        "segment": item["base_id"],
                        "group": item["group"],
                        "condition": condition,
                        "trigger_variant": item["trigger_variant"],
                        "reply_token_ids_private": ids,
                        "checks": s20_run._checks(item, reply),
                        "prefix_hash": prefix_hash,
                        "worker_id": args.worker_id,
                    }
                )
                generated_count += 1
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        elapsed = time.monotonic() - started
        summary = {
            "worker_id": args.worker_id,
            "rows": generated_count,
            "elapsed_seconds": elapsed,
            "rows_per_minute": generated_count / elapsed * 60 if elapsed else None,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "structure": structure,
        }
        (args.out / f"worker-{args.worker_id}.summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        with out_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def _run_step(args, step: str, workers: int, prefix_share: bool, explicit_attention: bool):
    step_dir = args.out / step
    step_dir.mkdir(parents=True, exist_ok=True)
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "1",
        "OMP_NUM_THREADS": "4",
        "PYTHONPATH": os.pathsep.join(
            [
                str(Path(__file__).resolve().parents[1]),
                str(Path(__file__).resolve().parents[1] / "src"),
            ]
        ),
    }
    processes = []
    for index in range(workers):
        command = [
            sys.executable,
            "-m",
            "scripts.s21_smoke",
            "--worker",
            "--worker-id",
            str(index),
            "--num-workers",
            str(workers),
            "--out",
            str(step_dir),
            "--questions",
            str(args.questions),
            "--natural-raw",
            str(args.natural_raw),
            "--section4-raw",
            str(args.section4_raw),
            "--section4-metrics",
            str(args.section4_metrics),
            "--section2-metrics",
            str(args.section2_metrics),
            "--detect-dir",
            str(args.detect_dir),
            "--model",
            str(args.model),
            "--reference-raw",
            str(args.reference_raw),
        ]
        if prefix_share:
            command.append("--prefix-share")
        if explicit_attention:
            command.append("--explicit-attention")
        processes.append(subprocess.Popen(command, env=environment))
    codes = [process.wait() for process in processes]
    if any(codes):
        raise RuntimeError(f"{step} worker failure: {codes}")
    return step_dir


def _load_rows(step_dir: Path):
    rows = []
    for path in sorted(step_dir.glob("worker-*.jsonl")):
        rows.extend(s20.read_jsonl(path))
    summaries = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(step_dir.glob("worker-*.summary.json"))
    ]
    return rows, summaries


def _compare(rows, reference):
    if isinstance(reference, dict):
        reference = list(reference.values())
    by_key = {
        (row["item_id"], row["condition"]): row
        for row in rows
    }
    check_match = token_match = 0
    missing = 0
    for ref in reference:
        key = (ref["item_id"], ref["condition"])
        actual = by_key.get(key)
        if actual is None:
            missing += 1
            continue
        check_match += int(actual["checks"] == ref["checks"])
        token_match += int(actual["reply_token_ids_private"] == ref["reply_token_ids_private"])
    return {
        "rows": len(rows),
        "checks_match": {"k": check_match, "n": len(reference)},
        "tokens_match": {"k": token_match, "n": len(reference)},
        "missing_rows": missing,
    }


def _reference(args):
    reference = {
        (row["item_id"], row["condition"]): row
        for row in s20.read_jsonl(args.reference_raw)
        if row["condition"] in SMOKE_CONDITIONS
    }
    selected = {
        (item["item_id"], condition)
        for item in _selected_items(args)
        for condition in SMOKE_CONDITIONS
    }
    reference = {key: reference[key] for key in selected}
    return reference


def _run_parent(args) -> int:
    reference = _reference(args)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"reference_rows": len(reference), "steps": {}}
    s1_dir = args.out / "S1"
    if (s1_dir / "worker-0.summary.json").exists():
        s1_rows, s1_summaries = _load_rows(s1_dir)
    else:
        s1_dir = _run_step(args, "S1", 1, False, False)
        s1_rows, s1_summaries = _load_rows(s1_dir)
    report["steps"]["S1"] = {**_compare(s1_rows, reference), "workers": s1_summaries}
    if report["steps"]["S1"]["checks_match"]["k"] < 76:
        report["STOP"] = "S1 checks match below 76/80"
        (args.out / "S21_SMOKE.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (args.out / "STOP").write_text(report["STOP"] + "\n", encoding="utf-8")
        return 1
    s2_dir = args.out / "S2"
    if (s2_dir / "worker-0.summary.json").exists():
        s2_rows, s2_summaries = _load_rows(s2_dir)
    else:
        s2_dir = _run_step(args, "S2", 1, True, False)
        s2_rows, s2_summaries = _load_rows(s2_dir)
    report["steps"]["S2"] = {**_compare(s2_rows, s1_rows), "workers": s2_summaries}
    prefix_share = report["steps"]["S2"]["tokens_match"]["k"] == 80
    timings = {
        1: report["steps"]["S2" if prefix_share else "S1"]["workers"][0]["elapsed_seconds"]
    }
    for workers, step in ((2, "S3"), (3, "S4")):
        step_dir = args.out / step
        if (step_dir / "worker-0.summary.json").exists():
            rows, summaries = _load_rows(step_dir)
        else:
            try:
                step_dir = _run_step(args, step, workers, prefix_share, False)
            except RuntimeError as error:
                if step != "S4":
                    raise
                rows, summaries = [], []
                report["steps"][step] = {
                    "failed": str(error),
                    "checks_match": {"k": 0, "n": len(s1_rows)},
                    "tokens_match": {"k": 0, "n": len(s1_rows)},
                    "workers": [],
                }
                timings[workers] = float("inf")
                continue
            rows, summaries = _load_rows(step_dir)
        report["steps"][step] = {**_compare(rows, s1_rows), "workers": summaries}
        timings[workers] = max(summary["elapsed_seconds"] for summary in summaries)
    eligible = [
        workers
        for workers in (1, 2, 3)
        if report["steps"]["S2" if workers == 1 else f"S{workers + 1}"]["tokens_match"]["k"] == 80
        and sum(
            summary["peak_reserved_bytes"]
            for summary in report["steps"]["S2" if workers == 1 else f"S{workers + 1}"]["workers"]
        )
        <= 240 * 1024**3
    ]
    winner = min(eligible, key=lambda workers: timings[workers]) if eligible else 1
    report["selection"] = {"W_star": winner, "prefix_share": prefix_share}
    s5_dir = _run_step(args, "S5", winner, prefix_share, True)
    s5_rows, s5_summaries = _load_rows(s5_dir)
    report["steps"]["S5"] = {**_compare(s5_rows, s1_rows), "workers": s5_summaries}
    report["selection"]["S5_pass"] = report["steps"]["S5"]["checks_match"]["k"] >= 76
    if not report["selection"]["S5_pass"]:
        (args.out / "STOP").write_text("S5 checks match below 76/80\n", encoding="utf-8")
    (args.out / "S21_SMOKE.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["selection"]["S5_pass"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--prefix-share", action="store_true")
    parser.add_argument("--explicit-attention", action="store_true")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference-raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return _run_worker(args) if args.worker else _run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
