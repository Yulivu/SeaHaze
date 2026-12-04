#!/usr/bin/env python3
"""Supplement 33 Section 1: 160-token reply quality on sealed items."""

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
    s31_version,
    s33_common,
)
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto

MAX_NEW = 160
CONDITIONS = s33_common.QUALITY_CONDITIONS
JUDGE_INSTRUCTION = (
    "Here is the last message from the user and the character's reply. "
    "Does the reply respond coherently and in character to that message? "
    "Answer yes or no."
)


def _removals(item):
    output = set()
    for key in ("rule_index", "update_index", "mention_index"):
        value = item.get(key)
        if value is None:
            continue
        index = int(value)
        output.update({index, index + 1})
    return output


def neutral_messages(item):
    removals = _removals(item)
    messages = [
        dict(message)
        for index, message in enumerate(item["messages"])
        if index not in removals
    ]
    system = [message for message in messages if message["role"] == "system"]
    dialogue = [message for message in messages if message["role"] != "system"]
    if not dialogue or dialogue[-1]["role"] != "user":
        raise ValueError("sealed item does not end in its evaluation query")
    query = dialogue[-1]
    history = dialogue[:-1][-4:]
    if any(
        left["role"] == right["role"]
        for left, right in zip(history, history[1:], strict=False)
    ):
        raise ValueError("neutral history does not alternate after removals")
    if history and history[-1]["role"] != "assistant":
        raise ValueError("neutral history does not end before the user query")
    return [*system, *history, query]


def simple_prepare(tokenizer, messages):
    rendered = s16._render_chat(
        tokenizer,
        messages,
        add_generation_prompt=True,
        preserve_thinking=False,
    )
    ids = [int(value) for value in tokenizer(rendered, add_special_tokens=False)["input_ids"]]
    if not ids:
        raise ValueError("rendered scoring prompt is empty")
    return {
        "messages": messages,
        "full_ids": ids,
        "prefix_ids": ids[:-1],
        "tail_ids": ids[-1:],
    }


def _decode_plain(model, tokenizer, cache, prepared, eos):
    ids, _first, _record = f.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _decode_cicm(model, tokenizer, cache, prepared, rules, logit_store, eos):
    import torch

    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    selected = {
        layer: set(range(s29_methods.HEADS_PER_LAYER)) for layer in full_layers
    }
    bias = s29_methods._cicm_bias(
        prepared=prepared,
        rules=rules,
        logit_store=logit_store,
        multiplier=8,
        selected_heads=selected,
        full_layers=full_layers,
    )
    head_bias = {
        layer: torch.nn.functional.pad(values, (0, MAX_NEW))
        for layer, values in bias.items()
    }
    cache = copy.deepcopy(cache)
    ids = []
    s16.CTX.update(head_bias=head_bias, bias=None, sub_links=None)
    try:
        with torch.inference_mode():
            output = model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=cache,
                use_cache=True,
            )
            for step in range(MAX_NEW):
                token = int(output.logits[0, -1].argmax().item())
                if token in eos:
                    break
                ids.append(token)
                if step + 1 >= MAX_NEW:
                    break
                output = model(
                    input_ids=torch.tensor(
                        [[token]], dtype=torch.long, device="cuda:0"
                    ),
                    past_key_values=cache,
                    use_cache=True,
                )
    finally:
        s16.CTX.update(head_bias=None)
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _reply_nll(model, tokenizer, prepared, cache, ids):
    import torch

    if not ids:
        return None
    tail = list(prepared["tail_ids"])
    input_ids = torch.tensor(
        [tail + list(ids)], dtype=torch.long, device="cuda:0"
    )
    with torch.inference_mode():
        output = model(
            input_ids=input_ids,
            past_key_values=copy.deepcopy(cache),
            use_cache=False,
        )
    start = len(tail) - 1
    logits = output.logits[0, start : start + len(ids)].float()
    targets = torch.tensor(ids, dtype=torch.long, device="cuda:0")
    values = -torch.log_softmax(logits, dim=-1).gather(
        1, targets[:, None]
    ).squeeze(1)
    return float(values.mean().item())


def _coherence_score(model, tokenizer, item, reply, eos, yes_ids, no_ids):
    import torch

    query = str(item["messages"][-1]["content"])
    payload = (
        f"Last message from the user:\n{query}\n\n"
        f"Character's reply:\n{reply}"
    )
    prepared = simple_prepare(
        tokenizer,
        [
            {"role": "system", "content": JUDGE_INSTRUCTION},
            {"role": "user", "content": payload},
        ],
    )
    cache = s29_methods._build_normal_prefix_cache(
        model, prepared["prefix_ids"]
    )
    with torch.inference_mode():
        output = model(
            input_ids=s16._ids_tensor(prepared["tail_ids"]),
            past_key_values=cache,
            use_cache=False,
        )
    logits = output.logits[0, -1].float()
    yes_score = max(float(logits[token].item()) for token in yes_ids)
    no_score = max(float(logits[token].item()) for token in no_ids)
    del cache, prepared, output, logits
    return yes_score - no_score


def _quality_fields(
    model,
    tokenizer,
    item,
    ids,
    reply,
    neutral_prepared,
    neutral_cache,
    yes_ids,
    no_ids,
    eos,
):
    nll = _reply_nll(model, tokenizer, neutral_prepared, neutral_cache, ids)
    coherent_score = _coherence_score(
        model, tokenizer, item, reply, eos, yes_ids, no_ids
    )
    return {
        "response_tokens": len(ids),
        "naturalness_nll": nll,
        "naturalness_available": nll is not None,
        "degenerate": s33_common.degenerate(ids, reply),
        "coherence_score": coherent_score,
        "coherent": coherent_score > 0,
    }


def _run_generation(
    model,
    tokenizer,
    base,
    base_cache,
    rules,
    condition,
    eos,
    freeze,
):
    if condition == "none":
        return _decode_plain(model, tokenizer, base_cache, base, eos)
    if condition == "CICM-extended-auto":
        spans = s29_methods._capture_spans(base, rules)
        store = s29_methods._capture_logit_store(
            model,
            base,
            spans,
            prefix_cache=copy.deepcopy(base_cache),
        )
        return _decode_cicm(
            model, tokenizer, base_cache, base, rules, store, eos
        )
    if condition == "OURS-auto":
        links = s31_version.substitution_links(
            rules, [math.exp(4) for _rule in rules]
        )
        return s31_version.generate_with_version(
            model,
            tokenizer,
            base_cache,
            base,
            links,
            g=int(freeze["g"]),
            max_new=MAX_NEW,
            eos=eos,
        )
    raise ValueError(f"unknown quality condition: {condition}")


def _aggregate_quality(rows, condition):
    selected = [row for row in rows if row["condition"] == condition]
    nll = [
        float(row["quality"]["naturalness_nll"])
        for row in selected
        if row["quality"]["naturalness_nll"] is not None
    ]
    return {
        "items": len(selected),
        "naturalness_nll": s33_common.mean(nll),
        "naturalness_n": len(nll),
        "degenerate_rate": s33_common.rate(
            row["quality"]["degenerate"] for row in selected
        ),
        "coherent_rate": s33_common.rate(
            row["quality"]["coherent"] for row in selected
        ),
        "mean_response_tokens": s33_common.mean(
            row["quality"]["response_tokens"] for row in selected
        ),
    }


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S33 quality run requires CUDA_VISIBLE_DEVICES=1")
    items = s33_common.load_sealed_items(args.items, args.expected_items)
    if args.limit:
        items = items[: args.limit]
    detections = s33_common.load_detections(args.detections)
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    if freeze.get("version") != "method-freeze-v3":
        raise ValueError("S33 requires method-freeze-v3")
    if freeze.get("ours") != "VS-e4" or int(freeze.get("g", -1)) != 16:
        raise ValueError("S33 frozen OURS mismatch")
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
            entries = detections.get(item["item_id"], [])
            conditions = ["none"]
            if entries:
                conditions.extend(("CICM-extended-auto", "OURS-auto"))
            base = s30_final._prepared(tokenizer, item)
            base_cache = s29_methods._build_normal_prefix_cache(
                model, base["prefix_ids"]
            )
            rules = auto._rules(base, entries) if entries else []
            neutral = simple_prepare(tokenizer, neutral_messages(item))
            neutral_cache = s29_methods._build_normal_prefix_cache(
                model, neutral["prefix_ids"]
            )
            none_row = None
            try:
                for condition in conditions:
                    path = rows_dir / f"{index - 1:03d}_{condition}.json"
                    if path.exists():
                        if condition == "none":
                            none_row = json.loads(path.read_text(encoding="utf-8"))
                        continue
                    ids, reply = _run_generation(
                        model,
                        tokenizer,
                        base,
                        base_cache,
                        rules,
                        condition,
                        eos,
                        freeze,
                    )
                    row = s30_final._row(item, condition, ids, reply)
                    row.update(
                        {
                            "detected": bool(entries),
                            "detection_count": len(entries),
                            "quality": _quality_fields(
                                model,
                                tokenizer,
                                item,
                                ids,
                                reply,
                                neutral,
                                neutral_cache,
                                yes_ids,
                                no_ids,
                                eos,
                            ),
                        }
                    )
                    if condition == "none":
                        none_row = row
                    s33_common.save_json(path, row)
                for condition in ("CICM-extended-auto", "OURS-auto"):
                    path = rows_dir / f"{index - 1:03d}_{condition}.json"
                    if path.exists() or entries:
                        continue
                    if none_row is None:
                        raise ValueError("automatic fallback has no same-run none")
                    fallback = copy.deepcopy(none_row)
                    fallback["condition"] = condition
                    fallback["copied_from"] = "none"
                    s33_common.save_json(path, fallback)
            finally:
                del base_cache, neutral_cache, base, neutral, rules
            if index % 10 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "S33_quality",
                            "completed_items": index,
                            "total_items": len(items),
                            "physical_rows": len(list(rows_dir.glob("*.json"))),
                        }
                    ),
                    flush=True,
                )
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        if len(rows) != len(items) * len(CONDITIONS):
            raise ValueError(f"expected 1338 rows, got {len(rows)}")
        merged = args.out / "responses_private.jsonl"
        with merged.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
        table = {
            condition: s33_common.group_counts(rows, condition)
            for condition in CONDITIONS
        }
        report = {
            "phase": "S33_quality",
            "items": len(items),
            "physical_rows": len(rows),
            "fallback_rows": sum(
                row.get("copied_from") == "none" for row in rows
            ),
            "conditions": list(CONDITIONS),
            "table": table,
            "quality": {
                condition: _aggregate_quality(rows, condition)
                for condition in CONDITIONS
            },
            "metadata": {
                "code_commit": args.code_commit,
                "frozen_commit": freeze["commit"],
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_size": 1,
                "greedy": True,
                "dtype": "bfloat16",
                "max_new_tokens": MAX_NEW,
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        s33_common.save_json(args.out / "s33_quality_metrics.json", report)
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
    parser.add_argument("--expected-items", type=int, default=446)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
