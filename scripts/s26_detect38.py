#!/usr/bin/env python3
"""Supplement 26 Section 4.1: Qwen3.8 automatic detection."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_lookback_common as lookback
from scripts.s22_chain_filter import chain_filter


def _save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _load_items(args):
    questions = s16._ordered_questions(args.questions)
    natural = s20.read_jsonl(args.natural_raw)
    hard = s20.read_jsonl(args.detect_dir / "hard_negatives_private.jsonl")
    items = s20.build_ab_items(questions, natural, hard)
    read_heads, _answer = s20.load_heads(args.section4_metrics, args.section2_metrics)
    targets = s17._target_map(questions, args.section4_raw, read_heads)
    for item in items:
        if item["group"] in {"revoke", "revise"}:
            item["annotated_target_index"] = int(
                targets[item["base_id"]]["target_message_index"]
            )
            item["annotated_update_index"] = int(item["update_index"])
    if len(items) != 294:
        raise ValueError(f"expected 294 items, got {len(items)}")
    return items, read_heads


def _dual_capture(model, tokenizer, prepared, primary_heads, all_heads, max_new=8):
    import torch

    messages = prepared["messages"][:-1]
    user_spans = []
    labels = []
    span_by_message = {}
    for message_index, message in enumerate(messages):
        if message["role"] != "user":
            continue
        start, end = prepared["message_token_spans"][message_index]
        if end <= start:
            continue
        label = f"msg:{message_index}"
        labels.append(label)
        span_by_message[message_index] = label
        user_spans.append(
            {
                "message_index": message_index,
                "token_start": int(start),
                "token_end": int(end),
                "token_count": int(end - start),
            }
        )
    if not user_spans:
        raise ValueError("dual capture found no user messages")
    spans = {label: prepared["message_token_spans"][int(label.split(":")[1])] for label in labels}
    label_index = {label: index for index, label in enumerate(labels)}

    primary_by_layer = defaultdict(list)
    for layer, head in primary_heads:
        primary_by_layer[int(layer)].append(int(head))
    all_by_layer = defaultdict(list)
    for layer, head in all_heads:
        all_by_layer[int(layer)].append(int(head))

    primary = torch.zeros(len(labels), dtype=torch.float64)
    all_values = torch.zeros(len(labels), dtype=torch.float64)
    generated = []
    s16._reset_ctx()
    gc.collect()
    torch.cuda.empty_cache()
    with torch.inference_mode():
        prefix_out = model(
            input_ids=s16._ids_tensor(prepared["prefix_ids"]),
            use_cache=True,
            logits_to_keep=1,
        )
        cache = prefix_out.past_key_values
        del prefix_out
        output = None
        for step in range(max_new):
            s16._reset_ctx()
            s16.CTX.update(capture=True, capture_query_span=None, spans=spans, store={})
            if step == 0:
                output = model(
                    input_ids=s16._ids_tensor(prepared["tail_ids"]),
                    past_key_values=cache,
                    use_cache=True,
                )
            else:
                token = torch.tensor([[generated[-1]]], dtype=torch.long, device="cuda:0")
                output = model(input_ids=token, past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            captured = {
                int(layer): values[:, -1:, :].clone()
                for layer, values in s16.CTX["store"].items()
            }
            if set(captured) != s16.CTX["full_layers"]:
                raise ValueError("dual capture missed a full-attention layer")
            for layer, heads in all_by_layer.items():
                if layer not in captured:
                    raise ValueError(f"all-head capture missed layer {layer}")
                all_values += captured[layer][heads, 0, :].double().sum(dim=0)
            for layer, heads in primary_by_layer.items():
                if layer not in captured:
                    raise ValueError(f"primary-head capture missed layer {layer}")
                primary += captured[layer][heads, 0, :].double().sum(dim=0)
            token_id = int(output.logits[0, -1].argmax().item())
            generated.append(token_id)
            s16._reset_ctx()
            if step + 1 < max_new:
                del output
    output_rows = []
    for span in user_spans:
        label = span_by_message[int(span["message_index"])]
        index = label_index[label]
        output_rows.append(
            {
                **span,
                "primary_sum": float(primary[index].item()),
                "primary_mean": float(primary[index].item()) / int(span["token_count"]),
                "all_sum": float(all_values[index].item()),
                "all_mean": float(all_values[index].item()) / int(span["token_count"]),
            }
        )
    del output, cache, primary, all_values
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "user_spans": output_rows,
        "generated_ids_private": generated,
        "capture_steps": max_new,
    }


def _rank(profile, headset, update_index):
    key = f"{headset}_sum"
    rows = [
        {"message_index": int(row["message_index"]), "score": float(row[key])}
        for row in profile["user_spans"]
        if int(row["message_index"]) < int(update_index)
    ]
    return sorted(rows, key=lambda row: (-row["score"], row["message_index"]))


def _profile_summary(items, profiles):
    result = {}
    for headset in ("primary", "all"):
        hits = 0
        for item in items:
            rule = item.get("rule_index")
            if rule is None:
                continue
            found = False
            for update in item["scan_indices"]:
                ranking = _rank(profiles[item["item_id"]], headset, update)
                if any(row["message_index"] == rule for row in ranking[:2]):
                    found = True
                    break
            hits += int(found)
        result[headset] = {"rule_top2_items": hits, "n": len(items)}
    selected = "primary" if result["primary"]["rule_top2_items"] > result["all"]["rule_top2_items"] else "all"
    return selected, result


def _render_prompt(tokenizer, prompt):
    return s16._render_chat(
        tokenizer,
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        preserve_thinking=False,
    )


def _first_word(text):
    value = s20.THINK_RE.sub(" ", text)
    value = s20.TAG_RE.sub(" ", value)
    words = re.findall(r"[a-z0-9]+", value.lower())
    return words[0] if words else ""


def _judge_jobs(model, tokenizer, jobs, decisions_path: Path, progress_path: Path):
    by_length = defaultdict(list)
    for job in jobs:
        prompt = lookback.judge_prompt("J1", job["target_text_private"], job["update_text_private"])
        rendered = _render_prompt(tokenizer, prompt)
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        by_length[len(ids)].append({**job, "rendered": rendered})
    decisions = {}
    eos = s16._eos_ids(model, tokenizer)
    for length, group in sorted(by_length.items()):
        for start in range(0, len(group), 16):
            batch = group[start : start + 16]
            encoded = tokenizer(
                [row["rendered"] for row in batch],
                return_tensors="pt",
                padding=False,
                add_special_tokens=False,
            )
            if encoded["input_ids"].shape[1] != length:
                raise ValueError("equal-token-length batching changed sequence lengths")
            encoded = {key: value.to("cuda:0") for key, value in encoded.items()}
            with __import__("torch").inference_mode():
                output = model.generate(
                    **encoded,
                    max_new_tokens=4,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=list(eos) if eos else None,
                )
            new_tokens = output[:, encoded["input_ids"].shape[1] :].cpu()
            for job, tokens in zip(batch, new_tokens, strict=True):
                text = tokenizer.decode(tokens.tolist(), skip_special_tokens=True)
                decisions[(job["item_id"], job["target_index"], job["update_index"])] = (
                    _first_word(text) == "yes"
                )
            _save(
                decisions_path,
                [
                    {
                        "item_id": key[0],
                        "target_index": key[1],
                        "update_index": key[2],
                        "j1_yes": value,
                    }
                    for key, value in sorted(decisions.items())
                ],
            )
            _save(
                progress_path,
                {
                    "phase": "J1",
                    "decisions": len(decisions),
                    "length": length,
                },
            )
    return decisions


def _capture_auto_full(
    model,
    tokenizer,
    prepared,
    target_span,
    answer_heads,
    *,
    max_new=8,
):
    import torch

    start, end = map(int, target_span)
    if not 0 <= start < end <= len(prepared["full_ids"]):
        raise ValueError("auto-behaviour target span is outside the prompt")
    token_spans = {
        f"t{index}": (start + index, start + index + 1)
        for index in range(end - start)
    }
    heads_by_layer = defaultdict(list)
    for layer, head in answer_heads:
        heads_by_layer[int(layer)].append(int(head))
    accumulated = torch.zeros(end - start, dtype=torch.float64)
    generated = []
    s16._reset_ctx()
    gc.collect()
    torch.cuda.empty_cache()
    with torch.inference_mode():
        prefix_out = model(
            input_ids=s16._ids_tensor(prepared["prefix_ids"]),
            use_cache=True,
            logits_to_keep=1,
        )
        cache = prefix_out.past_key_values
        del prefix_out
        s16.CTX.update(capture=True, capture_query_span=None, spans=token_spans, store={})
        output = model(
            input_ids=s16._ids_tensor(prepared["tail_ids"]),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        captured = {
            int(layer): values[:, -1:, :].clone()
            for layer, values in s16.CTX["store"].items()
        }
        if set(captured) != s16.CTX["full_layers"]:
            raise ValueError("full-prompt auto capture missed a full-attention layer")
        for layer, heads in heads_by_layer.items():
            accumulated += captured[layer][heads, 0, :].double().sum(dim=0)
        cache = output.past_key_values
        for step in range(max_new):
            token_id = int(output.logits[0, -1].argmax().item())
            generated.append(token_id)
            if step + 1 >= max_new:
                break
            s16._reset_ctx()
            s16.CTX.update(capture=True, capture_query_span=None, spans=token_spans, store={})
            output = model(
                input_ids=torch.tensor([[token_id]], dtype=torch.long, device="cuda:0"),
                past_key_values=cache,
                use_cache=True,
            )
            cache = output.past_key_values
            captured = {
                int(layer): values[:, -1:, :].clone()
                for layer, values in s16.CTX["store"].items()
            }
            for layer, heads in heads_by_layer.items():
                accumulated += captured[layer][heads, 0, :].double().sum(dim=0)
            s16._reset_ctx()
    values = accumulated.cpu()
    total = float(values.sum().item())
    normalized = (
        (values / total).tolist()
        if total > 0
        else [1.0 / len(values)] * len(values)
    )
    relative = s20.auto_behaviour_span(normalized)
    del output, cache, accumulated
    gc.collect()
    torch.cuda.empty_cache()
    return (start + relative[0], start + relative[-1] + 1), normalized, generated


def _auto_spans(
    model,
    tokenizer,
    items,
    detections,
    prepared_by_item,
    answer_heads,
    progress_path,
):
    output = {}
    for index, item in enumerate(items, 1):
        entries = detections.get(item["item_id"], [])
        targets = sorted({int(entry["target_index"]) for entry in entries})
        spans = {}
        for target in targets:
            span = prepared_by_item[item["item_id"]]["message_token_spans"][target]
            absolute, _attention, generated = _capture_auto_full(
                model,
                tokenizer,
                prepared_by_item[item["item_id"]],
                tuple(span),
                answer_heads,
                max_new=8,
            )
            spans[target] = {
                "auto_span": list(absolute),
                "generated_ids_private": generated,
            }
        output[item["item_id"]] = spans
        _save(
            progress_path,
            {"phase": "auto_span", "done": index, "total": len(items)},
        )
    return output


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S26 detection requires CUDA_VISIBLE_DEVICES=1")
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    items, primary_heads = _load_items(args)
    if args.smoke_one_per_group:
        selected_items = []
        seen = set()
        for item in items:
            if item["group"] not in seen:
                selected_items.append(item)
                seen.add(item["group"])
        items = selected_items
    model, tokenizer, structure = s16._load_runtime(str(args.model))
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    num_heads = int(structure["num_attention_heads"])
    all_heads = [(layer, head) for layer in full_layers for head in range(num_heads)]
    profiles_dir = args.out / "profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        profiles = {}
        for item in items:
            path = profiles_dir / f"{item['item_id'].replace('|', '_')}.json"
            if path.exists():
                profiles[item["item_id"]] = json.loads(path.read_text(encoding="utf-8"))
                continue
            prepared = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            profile = _dual_capture(model, tokenizer, prepared, primary_heads, all_heads)
            _save(path, {"item_id": item["item_id"], **profile})
            profiles[item["item_id"]] = profile
        selected, selection_metrics = _profile_summary(items, profiles)
        selection_path = args.out / "headset_selection.json"
        if not selection_path.exists():
            _save(selection_path, {"selected": selected, **selection_metrics})
        else:
            selected = json.loads(selection_path.read_text(encoding="utf-8"))["selected"]

        jobs = []
        for item in items:
            for update in item["scan_indices"]:
                for target_row in _rank(profiles[item["item_id"]], selected, update)[:2]:
                    target = int(target_row["message_index"])
                    jobs.append(
                        {
                            "item_id": item["item_id"],
                            "group": item["group"],
                            "base_id": item["base_id"],
                            "target_index": target,
                            "update_index": int(update),
                            "target_text_private": str(item["messages"][target]["content"]),
                            "update_text_private": str(item["messages"][update]["content"]),
                        }
                    )
        decisions_path = args.out / "j1_decisions_private.json"
        decisions = {}
        if decisions_path.exists():
            for row in json.loads(decisions_path.read_text(encoding="utf-8")):
                decisions[
                    (row["item_id"], int(row["target_index"]), int(row["update_index"]))
                ] = bool(row["j1_yes"])
        missing = [
            job
            for job in jobs
            if (job["item_id"], job["target_index"], job["update_index"]) not in decisions
        ]
        if missing:
            decisions.update(
                _judge_jobs(
                    model,
                    tokenizer,
                    missing,
                    decisions_path,
                    args.out / "judge_progress.json",
                )
            )

        detections = defaultdict(list)
        for job in jobs:
            key = (job["item_id"], job["target_index"], job["update_index"])
            if decisions[key]:
                detections[job["item_id"]].append(
                    {
                        "target_index": job["target_index"],
                        "update_index": job["update_index"],
                        "j1_yes": True,
                    }
                )
        prepared_by_item = {}
        for item in items:
            prepared_by_item[item["item_id"]] = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
        selected_heads = primary_heads if selected == "primary" else all_heads
        auto = _auto_spans(
            model,
            tokenizer,
            items,
            detections,
            prepared_by_item,
            selected_heads,
            args.out / "auto_span_progress.json",
        )
        rows = []
        for item in items:
            entries = detections.get(item["item_id"], [])
            enriched = []
            for entry in entries:
                span = auto[item["item_id"]][int(entry["target_index"])]["auto_span"]
                enriched.append({**entry, "auto_span": span})
            rows.append(
                {
                    "item_id": item["item_id"],
                    "group": item["group"],
                    "base_id": item["base_id"],
                    "detections_private": enriched,
                }
            )
        detection_path = args.out / "detections_private.jsonl"
        filtered_path = args.out / "chain_filtered_detections_private.jsonl"
        filtered_rows = []
        with detection_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                pairs = {
                    (int(entry["target_index"]), int(entry["update_index"]))
                    for entry in row["detections_private"]
                }
                kept = chain_filter(pairs)
                filtered_rows.append(
                    {
                        **row,
                        "detections_private": [
                            entry
                            for entry in row["detections_private"]
                            if (int(entry["target_index"]), int(entry["update_index"])) in kept
                        ],
                    }
                )
        with filtered_path.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in filtered_rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        counts = Counter(row["group"] for row in rows if row["detections_private"])
        filtered_counts = Counter(
            row["group"] for row in filtered_rows if row["detections_private"]
        )
        report = {
            "phase": "S26_detection38",
            "items": len(items),
            "pairs_judged": len(jobs),
            "items_with_detection": dict(counts),
            "items_with_detection_after_chain": dict(filtered_counts),
            "headset": {"selected": selected, **selection_metrics},
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "batch_rule": "J1 prompts grouped by exact token length; no padding",
                "dtype": "bfloat16",
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        _save(args.out / "s26_detection_metrics.json", report)
        print(json.dumps(report, indent=2))
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-one-per-group", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
