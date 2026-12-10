#!/usr/bin/env python3
"""P8 measured HF latency/cost and A1 query cost."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s22_f_run, s26_auto38, s31_version
from scripts.reset_p4_main import _indices, _span
from scripts.reset_p8_detection import _a1_prompt, _histories
from seahaze.reset.conditions import given_positions
from seahaze.reset.design import is_valid_type_operation
from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider

HF_CONDITIONS = ("none", "v4-given", "v4-auto")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _select(items: list[dict], detections: dict[str, list[dict]], count: int) -> list[dict]:
    candidates = [
        item
        for item in items
        if item["operation"] in {"revoke", "revise"}
        and detections.get(str(item["item_id"]))
        and is_valid_type_operation(str(item["reset_type"]), str(item["operation"]))
    ]
    by_operation = defaultdict(list)
    for item in candidates:
        by_operation[item["operation"]].append(item)
    selected = []
    cursor = 0
    operations = sorted(by_operation)
    while len(selected) < count:
        added = False
        for operation in operations:
            if cursor < len(by_operation[operation]) and len(selected) < count:
                selected.append(by_operation[operation][cursor])
                added = True
        if not added:
            break
        cursor += 1
    return selected


def _decode_timed(
    model,
    tokenizer,
    prepared,
    cache,
    eos,
    links,
    max_new,
):
    ids = []
    s16.CTX.update(
        sub_links=links or None,
        sub_g=16.0 if links else 1.0,
        sub_user_mask=(
            s31_version.user_mask_for_prepared(prepared, device="cuda:0")
            if links
            else None
        ),
        sub_record_user_mask=None,
        sub_aggregate=False,
    )
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            output = model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=cache,
                use_cache=True,
            )
            first_token_seconds = time.perf_counter() - started
            for step in range(max_new):
                token = int(output.logits[0, -1].argmax().item())
                if token in eos:
                    break
                ids.append(token)
                if step + 1 >= max_new:
                    break
                output = model(
                    input_ids=torch.tensor(
                        [[token]], dtype=torch.long, device="cuda:0"
                    ),
                    past_key_values=output.past_key_values,
                    use_cache=True,
                )
    finally:
        s16._reset_ctx()
    return ids, first_token_seconds, time.perf_counter() - started


def _quartiles(values: list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {"median": None, "q1": None, "q3": None, "n": 0}

    def quantile(fraction):
        return ordered[round((len(ordered) - 1) * fraction)]

    return {
        "median": statistics.median(ordered),
        "q1": quantile(0.25),
        "q3": quantile(0.75),
        "n": len(ordered),
    }


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P8 latency requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)
    detections = {
        str(row["item_id"]): row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    selected = _select(items, detections, args.count)
    model, tokenizer, structure = s16._load_runtime(str(args.model))
    eos = s16._eos_ids(model, tokenizer)
    observations = []
    try:
        for round_index in range(args.rounds):
            for item_index, item in enumerate(selected):
                conditions = list(HF_CONDITIONS)
                shift = (round_index + item_index) % len(conditions)
                conditions = conditions[shift:] + conditions[:shift]
                for condition in conditions:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    condition_started = time.perf_counter()
                    prepared = s17._prepare_messages(
                        tokenizer,
                        item["messages"],
                        target_index=None,
                        preserve_thinking=False,
                    )
                    cache = s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
                    links = []
                    if condition == "v4-given":
                        pos = given_positions(item)
                        links = [
                            {
                                "old": _indices(_span(prepared, pos["setting_message_index"])),
                                "new": _indices(_span(prepared, pos["update_message_index"])),
                                "r": math.exp(4),
                            }
                        ]
                    elif condition == "v4-auto":
                        links = [
                            s31_version.make_link(rule, math.exp(4))
                            for rule in s26_auto38._rules(
                                prepared,
                                detections[str(item["item_id"])],
                            )
                        ]
                    ids, first_seconds, generation_seconds = _decode_timed(
                        model,
                        tokenizer,
                        prepared,
                        cache,
                        eos,
                        links,
                        args.max_new_tokens,
                    )
                    elapsed = time.perf_counter() - condition_started
                    observations.append(
                        {
                            "item_id": item["item_id"],
                            "base_id": item["base_id"],
                            "round": round_index,
                            "condition": condition,
                            "first_token_seconds": elapsed
                            - generation_seconds
                            + first_seconds,
                            "total_seconds": elapsed,
                            "prefill_tokens": len(prepared["full_ids"]),
                            "generated_tokens": len(ids),
                            "answer_forward_calls": 1 + max(0, len(ids) - 1),
                            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                        }
                    )
                    del cache, prepared
                    torch.cuda.empty_cache()
            print(
                json.dumps(
                    {
                        "phase": "p8_hf_latency",
                        "round": round_index + 1,
                        "rounds": args.rounds,
                    }
                ),
                flush=True,
            )
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()

    pair_values = defaultdict(list)
    keyed = {
        (row["item_id"], row["round"], row["condition"]): row
        for row in observations
    }
    for item in selected:
        for round_index in range(args.rounds):
            none = keyed.get((item["item_id"], round_index, "none"))
            if none is None:
                continue
            for condition in ("v4-given", "v4-auto"):
                value = keyed.get((item["item_id"], round_index, condition))
                if value is None:
                    continue
                pair_values[(condition, "first_token")].append(
                    value["first_token_seconds"] / none["first_token_seconds"]
                )
                pair_values[(condition, "total")].append(
                    value["total_seconds"] / none["total_seconds"]
                )

    histories, _item_history = _histories(selected)
    provider = VLLMTextProvider(
        LocalRuntimeConfig(
            model_path=str(args.model),
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.vllm_memory,
            max_num_seqs=4,
            chat_template_kwargs={"enable_thinking": False},
        )
    )
    a1_observations = []
    for history in histories:
        started = time.perf_counter()
        result = provider.generate(
            [
                {
                    "item_id": history["history_id"],
                    "messages": _a1_prompt(history),
                }
            ],
            max_new_tokens=120,
        )[0]
        a1_observations.append(
            {
                "history_id": history["history_id"],
                "seconds": time.perf_counter() - started,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
            }
        )
    del provider
    torch.cuda.empty_cache()

    condition_summary = {}
    for condition in HF_CONDITIONS:
        rows = [row for row in observations if row["condition"] == condition]
        condition_summary[condition] = {
            "observations": len(rows),
            "first_token_seconds": _quartiles(
                [row["first_token_seconds"] for row in rows]
            ),
            "total_seconds": _quartiles([row["total_seconds"] for row in rows]),
            "prefill_tokens": _quartiles([row["prefill_tokens"] for row in rows]),
            "generated_tokens": _quartiles(
                [row["generated_tokens"] for row in rows]
            ),
            "answer_forward_calls": _quartiles(
                [row["answer_forward_calls"] for row in rows]
            ),
            "peak_allocated_bytes": max(
                row["peak_allocated_bytes"] for row in rows
            ),
        }
    report = {
        "items": len(selected),
        "rounds": args.rounds,
        "history_count": len(histories),
        "conditions": condition_summary,
        "paired_ratios": {
            f"{condition}:{metric}": _quartiles(values)
            for (condition, metric), values in sorted(pair_values.items())
        },
        "a1_query": {
            "observations": len(a1_observations),
            "seconds": _quartiles([row["seconds"] for row in a1_observations]),
            "input_tokens": _quartiles(
                [row["input_tokens"] for row in a1_observations]
            ),
            "output_tokens": _quartiles(
                [row["output_tokens"] for row in a1_observations]
            ),
            "offline_callable": True,
        },
        "audit_25883": {
            "per_item_user_messages": 25883,
            "unique_history_user_messages": 17019,
            "unique_histories": 336,
            "resolution": (
                "25,883 is the per-item scan total across 489 items; "
                "Q2 reused the same per-item scan loop. It is not the "
                "unique-history count."
            ),
        },
        "accounting": {
            "v4-given": "attention rewrite in the same one full-history prefill",
            "v4-auto": "D-1 positions are offline-cacheable; no answer-time detection scan",
            "a1-query": "one full-context vLLM query; reported separately as offline-cacheable",
        },
        "structure": structure,
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "p8_latency_report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: report[key] for key in ("items", "history_count", "paired_ratios")}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--vllm-memory", type=float, default=0.55)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
