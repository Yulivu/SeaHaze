#!/usr/bin/env python3
"""Supplement 30 Section 3: public CICM data with frozen development heads."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s21_core, s26_cicm, s29_methods
from scripts import s22_f_run as f

CONDITIONS = ("none", "remind-value", "remind-original", "CICM-original", "b1")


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


def _parse_setting(name):
    prefix = "cicm-k"
    if not name.startswith(prefix):
        raise ValueError(f"invalid CICM setting: {name}")
    heads, multiplier = name[len(prefix) :].split("-m")
    return int(heads), int(multiplier)


def _index_spans(indices):
    values = sorted(set(int(value) for value in indices))
    if not values:
        return []
    spans = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        spans.append((start, previous + 1))
        start = previous = value
    spans.append((start, previous + 1))
    return spans


def _capture_public_logits(model, prepared, row):
    old, current_span, _update = s26_cicm._spans(prepared, row)
    old_indices = {
        int(index) for values, _message in old for index in values
    }
    spans = {
        "p0": {
            "current": [tuple(current_span)],
            "old": _index_spans(old_indices),
        }
    }
    cache = s29_methods._build_normal_prefix_cache(
        model, prepared["prefix_ids"]
    )
    store = s29_methods._capture_logit_store(
        model,
        prepared,
        spans,
        prefix_cache=cache,
    )
    for layer in store:
        store[layer]["p0"]["current_indices"] = list(current_span)
        store[layer]["p0"]["old_indices"] = sorted(old_indices)
    return store, cache


def _decode_cicm_16(model, tokenizer, prepared, bias, eos, cache):
    import torch

    cache = copy.deepcopy(cache)
    s16.CTX.update(head_bias=bias, bias=None, capture_logit_spans=None)
    ids = []
    try:
        with torch.inference_mode():
            output = model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=cache,
                use_cache=True,
            )
            s16.CTX["head_bias"] = None
            for _step in range(s26_cicm.MAX_NEW):
                token = int(output.logits[0, -1].argmax().item())
                if token in eos:
                    break
                ids.append(token)
                output = model(
                    input_ids=torch.tensor([[token]], dtype=torch.long, device="cuda:0"),
                    past_key_values=cache,
                    use_cache=True,
                )
    finally:
        s16.CTX["head_bias"] = None
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _public_cicm_bias(
    store,
    ranking,
    multiplier,
    full_layers,
    key_len,
    device="cuda:0",
):
    import torch

    selected = defaultdict(set)
    for row in ranking:
        selected[int(row["layer"])].add(int(row["head"]))
    first = store[full_layers[0]]["p0"]
    output = {
        layer: torch.zeros(
            (s29_methods.HEADS_PER_LAYER, key_len),
            dtype=torch.float32,
            device=device,
        )
        for layer in full_layers
    }
    current_indices = torch.tensor(
        first["current_indices"], dtype=torch.long, device=device
    )
    old_indices = torch.tensor(
        first["old_indices"], dtype=torch.long, device=device
    )
    for layer in full_layers:
        beta = s29_methods._beta_for_pair(store[layer]["p0"], multiplier)
        for head in selected[layer]:
            output[layer][head, current_indices] += beta[head]
            output[layer][head, old_indices] -= beta[head]
    return output


def _summary(rows, dropped):
    output = {}
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[row["condition"]].append(row)
    for condition in CONDITIONS:
        values = by_condition[condition]
        counts = Counter(row["classification"] for row in values)
        by_k = {}
        for overwrite_count in sorted({int(row["k_overwrites"]) for row in values}):
            selected = [
                row
                for row in values
                if int(row["k_overwrites"]) == overwrite_count
            ]
            by_k[str(overwrite_count)] = {
                "n": len(selected),
                "correct": sum(
                    row["classification"] == "correct" for row in selected
                ),
                "old": sum(row["classification"] == "old" for row in selected),
                "other_variable": sum(
                    row["classification"] == "other-variable"
                    for row in selected
                ),
                "other": sum(
                    row["classification"] == "other" for row in selected
                ),
            }
        output[condition] = {
            "n": len(values),
            "correct": counts["correct"],
            "old": counts["old"],
            "other_variable": counts["other-variable"],
            "other": counts["other"],
            "by_k_overwrites": by_k,
        }
    return {"conditions": output, "dropped": dict(dropped)}


def run(args) -> int:
    import torch

    if (
        not args.summarize_only
        and os.environ.get("CUDA_VISIBLE_DEVICES") != "1"
    ):
        raise RuntimeError("S30 public run requires CUDA_VISIBLE_DEVICES=1")
    raw = list(s20.read_jsonl(args.data))
    dropped = Counter()
    valid = []
    for row in raw:
        ok, reason = s26_cicm._validate(row)
        if ok:
            valid.append(row)
        else:
            dropped[reason] += 1
    if len(valid) != 1200:
        raise ValueError(f"expected 1200 valid public rows, got {len(valid)}")
    grid = json.loads(args.cicm_grid.read_text(encoding="utf-8"))
    setting = str(grid["original"]["selected"])
    head_count, multiplier = _parse_setting(setting)
    ranking = json.loads(args.head_selection.read_text(encoding="utf-8"))["ranking"][
        :head_count
    ]
    if len(ranking) != head_count:
        raise ValueError("public CICM setting exceeds the frozen ranking")
    if args.summarize_only:
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((args.out / "rows").glob("*.json"))
        ]
        if len(rows) != len(valid) * len(CONDITIONS):
            raise ValueError(
                f"expected {len(valid) * len(CONDITIONS)} public rows, got {len(rows)}"
            )
        report = {
            "phase": "S30_public_cicm",
            "selected": setting,
            "summary": _summary(rows, dropped),
            "metadata": {
                "code_commit": s20.code_commit(),
                "dataset_revision": args.revision,
                "rows": len(rows),
                "max_new_tokens": s26_cicm.MAX_NEW,
                "summarize_only": True,
                "processes": 0,
            },
        }
        _save(args.out / "s30_public_metrics.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for index, row in enumerate(valid, start=1):
            base = s17._prepare_messages(
                tokenizer,
                s26_cicm._messages(row, "none"),
                target_index=None,
                preserve_thinking=False,
            )
            base_cache = None
            for condition in CONDITIONS:
                path = rows_dir / f"{row['id']}_{condition}.json"
                if path.exists():
                    continue
                if condition in {"none", "remind-value", "remind-original", "b1"}:
                    prepared = (
                        base
                        if condition in {"none", "b1"}
                        else s17._prepare_messages(
                            tokenizer,
                            s26_cicm._messages(row, condition),
                            target_index=None,
                            preserve_thinking=False,
                        )
                    )
                    cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                    try:
                        result = s26_cicm._run_condition(
                            model,
                            tokenizer,
                            prepared,
                            condition,
                            row,
                            cache,
                            eos,
                        )
                    finally:
                        del cache
                else:
                    if base_cache is None:
                        base_cache = s29_methods._build_normal_prefix_cache(
                            model, base["prefix_ids"]
                        )
                    store, _capture_cache = _capture_public_logits(
                        model, base, row
                    )
                    bias = _public_cicm_bias(
                        store,
                        ranking,
                        multiplier,
                        full_layers,
                        len(base["full_ids"]),
                    )
                    ids, reply = _decode_cicm_16(
                        model,
                        tokenizer,
                        base,
                        bias,
                        eos,
                        base_cache,
                    )
                    result = {
                        "condition": condition,
                        "classification": s26_cicm.classify(
                            reply,
                            str(row["current_value"]),
                            list(row["stale_values"]),
                            list(row["all_controlled_values"]),
                        ),
                        "output_token_ids_private": ids,
                    }
                saved = {
                    "item_id": row["id"],
                    "k_overwrites": int(row["k_overwrites"]),
                    "stale_distance_bin": str(
                        row["competition"].get(
                            "same_slot_stale_distance_bin", "UNKNOWN"
                        )
                    ),
                    **result,
                }
                _save(path, saved)
            if base_cache is not None:
                del base_cache
            if index % 25 == 0 or index == len(valid):
                print(
                    json.dumps(
                        {
                            "phase": "S30_public",
                            "completed": index,
                            "total": len(valid),
                        }
                    ),
                    flush=True,
                )
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        report = {
            "phase": "S30_public_cicm",
            "selected": setting,
            "summary": _summary(rows, dropped),
            "metadata": {
                "code_commit": s20.code_commit(),
                "dataset_revision": args.revision,
                "rows": len(rows),
                "max_new_tokens": s26_cicm.MAX_NEW,
                "elapsed_seconds": time.monotonic() - started,
                "structure": structure,
                "processes": 1,
            },
        }
        _save(args.out / "s30_public_metrics.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return 0
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--cicm-grid", type=Path, required=True)
    parser.add_argument("--head-selection", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summarize-only", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
