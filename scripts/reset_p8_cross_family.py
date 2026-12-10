#!/usr/bin/env python3
"""P8 cross-family HF runner for v4 and V-Steer with given positions."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import torch

from scripts import s12_vsteer, s22_f_run, s26_detect38, s31_version
from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts.reset_p4_main import _indices, _latest_messages, _random_links, _run_link, _span
from seahaze.reset.conditions import given_positions

CONDITIONS = (
    "none",
    "latest",
    "v4-given",
    "v-steer-given-whole",
    "v4-auto",
    "v4-random-20261209",
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _fallback_heads(structure: dict) -> dict[int, list[int]]:
    per_layer = structure.get("full_layer_num_key_value_heads", {})
    return {
        int(layer): list(
            range(
                int(
                    per_layer.get(
                        str(layer),
                        per_layer.get(
                            layer,
                            structure["num_key_value_heads"],
                        ),
                    )
                )
            )
        )
        for layer in structure["full_attention_layers_zero_based"]
    }


def _selected_heads_for_structure(
    stats: list[dict],
    structure: dict,
) -> dict[int, list[int]]:
    output = {}
    n_q = int(structure["num_attention_heads"])
    per_layer = structure.get("full_layer_num_key_value_heads", {})
    for row in stats:
        if float(row["mean_delta"]) <= 0:
            continue
        layer = int(row["layer"])
        head = int(row["head"])
        n_kv = int(
            per_layer.get(
                str(layer),
                per_layer.get(layer, structure["num_key_value_heads"]),
            )
        )
        if n_q % n_kv:
            raise ValueError("query-head count is not divisible by layer KV-head count")
        output.setdefault(layer, []).append(head // (n_q // n_kv))
    return {layer: sorted(set(heads)) for layer, heads in output.items()}


def _run(model, tokenizer, prepared, cache, eos, links, max_new):
    return _run_link(model, tokenizer, prepared, cache, eos, links, max_new)


def _run_version(model, tokenizer, prepared, cache, eos, links, max_new):
    mask = s31_version.user_mask_for_prepared(prepared, device="cuda:0")
    return s31_version.generate_with_version(
        model,
        tokenizer,
        cache,
        prepared,
        links,
        g=16,
        max_new=max_new,
        eos=eos,
        user_mask=mask,
    )


def _auto_spans(
    model,
    tokenizer,
    prepared: dict,
    entries: list[dict],
    all_heads: list[tuple[int, int]],
    path: Path,
    item_id: str,
) -> dict[int, list[int]]:
    payload = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {"spans": {}}
    )
    item_spans = payload["spans"].setdefault(str(item_id), {})
    latest = {}
    for entry in entries:
        target = int(entry["target_index"])
        update = int(entry["update_index"])
        if target not in latest or update > int(latest[target]["update_index"]):
            latest[target] = entry
    output = {}
    changed = False
    for target in sorted(latest):
        key = str(target)
        if key not in item_spans:
            span, _attention, _generated = s26_detect38._capture_auto_full(
                model,
                tokenizer,
                prepared,
                tuple(prepared["message_token_spans"][target]),
                all_heads,
                max_new=8,
            )
            item_spans[key] = list(span)
            changed = True
        output[target] = list(item_spans[key])
    if changed:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    return output


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P8 cross-family run requires CUDA_VISIBLE_DEVICES=1")
    items = _read_jsonl(args.items)
    if args.smoke_items:
        items = items[: args.smoke_items]
    detections = {
        str(row["item_id"]): row.get("detections_private", [])
        for row in _read_jsonl(args.detections)
    }
    model, tokenizer, structure = s16._load_runtime(str(args.model))
    eos = s16._eos_ids(model, tokenizer)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    head_selection = {"source": "not_run", "heads": {}}
    all_heads = [
        (int(layer), head)
        for layer in structure["full_attention_layers_zero_based"]
        for head in range(int(structure["num_attention_heads"]))
    ]
    discovery = [
        item
        for item in items
        if item["operation"] in {"revoke", "revise"}
        and given_positions(item)["setting_message_index"] is not None
    ][: args.head_discovery_items]
    if not args.skip_head_discovery and discovery:
        try:
            discovered = s12_vsteer._discover_heads(
                model,
                tokenizer,
                structure,
                discovery,
                args.out,
                "whole_rule",
            )
            selected_heads = _selected_heads_for_structure(
                discovered["stats_private"],
                structure,
            )
            head_selection = {
                "source": "discovered",
                "items": len(discovery),
                "layers": len(selected_heads),
                "heads": selected_heads,
            }
            if not selected_heads:
                raise RuntimeError("V-Steer discovery selected no positive-mean heads")
        except Exception as error:
            selected_heads = _fallback_heads(structure)
            head_selection = {
                "source": "all_full_layer_kv_heads_fallback",
                "error_type": type(error).__name__,
                "error": str(error),
                "layers": len(selected_heads),
                "heads": selected_heads,
            }
    else:
        selected_heads = _fallback_heads(structure)
        head_selection = {
            "source": "all_full_layer_kv_heads_fallback",
            "items": 0,
            "layers": len(selected_heads),
            "heads": selected_heads,
        }
    (args.out / "head_selection_result.json").write_text(
        json.dumps(head_selection, indent=2) + "\n",
        encoding="utf-8",
    )
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            entries = detections.get(str(item["item_id"]), [])
            base = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            cache = s22_f_run.s21_core.read_prefix(model, base["prefix_ids"])
            try:
                auto_spans = (
                    _auto_spans(
                        model,
                        tokenizer,
                        base,
                        entries,
                        all_heads,
                        args.out / "auto_spans_private.json",
                        str(item["item_id"]),
                    )
                    if entries
                    else {}
                )
                none_path = rows_dir / f"{item_index:03d}_none.json"
                if none_path.exists():
                    none = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = _run(
                        model,
                        tokenizer,
                        base,
                        cache,
                        eos,
                        [],
                        args.max_new_tokens,
                    )
                    none = {
                        "item_id": item["item_id"],
                        "base_id": item.get("base_id"),
                        "condition": "none",
                        "output_token_ids_private": ids,
                        "reply_private": reply,
                    }
                    _write(none_path, none)
                for condition in CONDITIONS:
                    path = rows_dir / f"{item_index:03d}_{condition}.json"
                    if path.exists() or condition == "none":
                        continue
                    copied = False
                    pos = given_positions(item)
                    if condition == "latest":
                        prepared = s17._prepare_messages(
                            tokenizer,
                            _latest_messages(item),
                            target_index=None,
                            preserve_thinking=False,
                        )
                        prepared_cache = s22_f_run.s21_core.read_prefix(
                            model, prepared["prefix_ids"]
                        )
                        ids, reply = _run(
                            model,
                            tokenizer,
                            prepared,
                            prepared_cache,
                            eos,
                            [],
                            args.max_new_tokens,
                        )
                        del prepared_cache, prepared
                    elif condition in {"v4-given", "v-steer-given-whole"}:
                        if (
                            item["operation"] not in {"revoke", "revise"}
                            or pos["setting_message_index"] is None
                            or pos["update_message_index"] is None
                        ):
                            copied = True
                        elif condition == "v4-given":
                            links = [
                                {
                                    "old": _indices(
                                        _span(base, pos["setting_message_index"])
                                    ),
                                    "new": _indices(
                                        _span(base, pos["update_message_index"])
                                    ),
                                    "r": math.exp(4),
                                }
                            ]
                            ids, reply = _run_version(
                                model,
                                tokenizer,
                                base,
                                cache,
                                eos,
                                links,
                                args.max_new_tokens,
                            )
                        else:
                            a_mask = s12_vsteer._span_mask(
                                len(base["full_ids"]),
                                *base["message_token_spans"][
                                    pos["update_message_index"]
                                ],
                            )
                            b_mask = s12_vsteer._span_mask(
                                len(base["full_ids"]),
                                *base["message_token_spans"][
                                    pos["setting_message_index"]
                                ],
                            )
                            ids, reply = s12_vsteer._vsteer_generate(
                                model,
                                tokenizer,
                                base,
                                selected_heads,
                                a_mask,
                                b_mask,
                                eos,
                                args.max_new_tokens,
                            )
                    elif condition == "v4-auto":
                        if not entries:
                            copied = True
                        else:
                            latest = {}
                            for entry in entries:
                                target = int(entry["target_index"])
                                update = int(entry["update_index"])
                                if target not in latest or update > int(
                                    latest[target]["update_index"]
                                ):
                                    latest[target] = entry
                            links = [
                                {
                                    "old": _indices(auto_spans[target]),
                                    "new": _indices(
                                        _span(base, int(entry["update_index"]))
                                    ),
                                    "r": math.exp(4),
                                }
                                for target, entry in sorted(latest.items())
                            ]
                            ids, reply = _run_version(
                                model,
                                tokenizer,
                                base,
                                cache,
                                eos,
                                links,
                                args.max_new_tokens,
                            )
                    elif condition == "v4-random-20261209":
                        if not entries:
                            copied = True
                        else:
                            links = _random_links(
                                base,
                                entries,
                                20261209,
                                given=False,
                            )
                            ids, reply = _run_version(
                                model,
                                tokenizer,
                                base,
                                cache,
                                eos,
                                links,
                                args.max_new_tokens,
                            )
                    else:
                        raise ValueError(condition)
                    row = (
                        {
                            **none,
                            "condition": condition,
                            "copied_from": "none_not_applicable_or_no_detection",
                        }
                        if copied
                        else {
                            "item_id": item["item_id"],
                            "base_id": item.get("base_id"),
                            "condition": condition,
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                        }
                    )
                    _write(path, row)
            finally:
                del cache, base
                torch.cuda.empty_cache()
            if (item_index + 1) % 5 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "p8_cross_family",
                            "done": item_index + 1,
                            "total": len(items),
                            "elapsed_seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(rows_dir.glob("*.json"))]
    with (args.out / "p8_cross_family_rows_private.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report = {
        "items": len(items),
        "rows": len(rows),
        "conditions": list(CONDITIONS),
        "elapsed_seconds": time.monotonic() - started,
        "structure": structure,
        "head_selection": head_selection["source"],
        "condition_counts": dict(sorted(Counter(row["condition"] for row in rows).items())),
    }
    (args.out / "p8_cross_family_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--head-discovery-items", type=int, default=16)
    parser.add_argument("--skip-head-discovery", action="store_true")
    parser.add_argument("--smoke-items", type=int)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
