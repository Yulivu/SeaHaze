#!/usr/bin/env python3
"""Run the P4 given-position method comparison on one item shard."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from scripts import reset_p4_main as main
from scripts import s12_vsteer, s22_f_run, s24_replay, s29_methods, s31_version
from scripts import s16_attention as s16
from seahaze.reset.conditions import given_positions

CONDITIONS = (
    "none",
    "v4-given",
    "v-steer-given-whole",
    "VS-inf-given",
    "CICM-extended-given",
    "CICM-original-given",
    "InstABoost-given",
    "v4-given-g1",
    "v4-given-no-protect",
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _rule(prepared, target: int, update: int) -> dict:
    target_span = main._span(prepared, target)
    update_span = main._span(prepared, update)
    return {
        "rule_index": target,
        "update_index": update,
        "msg": target_span,
        "action": target_span,
        "update": update_span,
    }


def _run_version_with_mask(model, tokenizer, prepared, cache, eos, links, g, max_new, user_mask):
    return s31_version.generate_with_version(
        model,
        tokenizer,
        cache,
        prepared,
        links,
        g=g,
        max_new=max_new,
        eos=eos,
        user_mask=user_mask,
        record_user_mask=user_mask,
    )


def _run_condition(
    model,
    tokenizer,
    prepared,
    cache,
    eos,
    condition,
    selected_heads,
    original_heads,
    full_layers,
    structure,
    max_new,
):
    positions = given_positions({"positions": prepared["_item_positions"]})
    target = positions["setting_message_index"]
    update = positions["update_message_index"]
    if condition == "none":
        return main._run_link(model, tokenizer, prepared, cache, eos, [], max_new)
    if condition in {"v4-given", "v4-given-g1", "v4-given-no-protect"}:
        links = [
            {
                "old": main._indices(main._span(prepared, target)),
                "new": main._indices(main._span(prepared, update)),
                "r": math.exp(4),
            }
        ]
        user_mask = None
        if condition != "v4-given-no-protect":
            user_mask = s31_version.user_mask_for_prepared(prepared, device="cuda:0")
        return _run_version_with_mask(
            model,
            tokenizer,
            prepared,
            cache,
            eos,
            links,
            1 if condition == "v4-given-g1" else 16,
            max_new,
            user_mask=user_mask,
        )
    rule = _rule(prepared, target, update)
    if condition == "VS-inf-given":
        return main._run_link(
            model,
            tokenizer,
            prepared,
            cache,
            eos,
            [s24_replay._rule_link(rule, "b", 1.0, "cuda:0")],
            max_new,
        )
    if condition == "v-steer-given-whole":
        a_mask = s12_vsteer._span_mask(
            len(prepared["full_ids"]),
            *prepared["message_token_spans"][update],
        )
        b_mask = s12_vsteer._span_mask(
            len(prepared["full_ids"]),
            *prepared["message_token_spans"][target],
        )
        return s12_vsteer._vsteer_generate(
            model,
            tokenizer,
            prepared,
            selected_heads,
            a_mask,
            b_mask,
            eos,
            max_new,
        )
    if condition.startswith("CICM"):
        spans = {
            "p0": {
                "current": [tuple(prepared["message_token_spans"][update])],
                "old": [tuple(prepared["message_token_spans"][target])],
            }
        }
        store = s29_methods._capture_logit_store(
            model,
            prepared,
            spans,
            prefix_cache=cache,
        )
        selected = (
            original_heads
            if condition == "CICM-original-given"
            else {layer: set(range(int(structure["num_attention_heads"]))) for layer in full_layers}
        )
        bias = s29_methods._cicm_bias(
            prepared=prepared,
            rules=[rule],
            logit_store=store,
            multiplier=8,
            selected_heads=selected,
            full_layers=full_layers,
        )
        return s29_methods._decode_cicm(
            model,
            tokenizer,
            prepared,
            bias,
            eos,
            base_cache=cache,
            last_only=condition == "CICM-original-given",
        )
    if condition == "InstABoost-given":
        bias = s29_methods._full_bias(prepared, [rule], 15)
        return s29_methods._decode_full(model, tokenizer, prepared, bias, eos)
    raise ValueError(condition)


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P4 given comparison requires CUDA_VISIBLE_DEVICES=1")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard")
    items = _read_jsonl(args.items)[args.shard_index :: args.shard_count]
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    selection = json.loads(args.head_selection.read_text(encoding="utf-8"))
    ranking = json.loads(args.cicm_ranking.read_text(encoding="utf-8"))["ranking"]
    selected_heads = s12_vsteer._selected_heads(
        selection["stats_private"],
        n_q=int(structure["num_attention_heads"]),
        n_kv=int(structure["num_key_value_heads"]),
    )
    original_heads = {}
    for row in ranking[: args.cicm_heads]:
        original_heads.setdefault(int(row["layer"]), set()).add(int(row["head"]))
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            prepared = main.s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            prepared["_item_positions"] = item["positions"]
            cache = main.s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
            try:
                none_path = rows_dir / f"{item_index:03d}_none.json"
                if none_path.exists():
                    none = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = _run_condition(
                        model,
                        tokenizer,
                        prepared,
                        cache,
                        eos,
                        "none",
                        selected_heads,
                        original_heads,
                        full_layers,
                        structure,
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
                    positions = given_positions(item)
                    if (
                        item["operation"] not in {"revoke", "revise"}
                        or positions["setting_message_index"] is None
                        or positions["update_message_index"] is None
                    ):
                        row = {**none, "condition": condition, "copied_from": "none_not_applicable"}
                    else:
                        ids, reply = _run_condition(
                            model,
                            tokenizer,
                            prepared,
                            cache,
                            eos,
                            condition,
                            selected_heads,
                            original_heads,
                            full_layers,
                            structure,
                            args.max_new_tokens,
                        )
                        row = {
                            "item_id": item["item_id"],
                            "base_id": item.get("base_id"),
                            "condition": condition,
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                        }
                    _write(path, row)
            finally:
                del cache, prepared
                torch.cuda.empty_cache()
            if (item_index + 1) % 5 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "p4_given_compare",
                            "done": item_index + 1,
                            "total": len(items),
                            "elapsed": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
    finally:
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(rows_dir.glob("*.json"))]
    with (args.out / "given_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": list(CONDITIONS),
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.out / "given_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main_cli() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--head-selection", type=Path, required=True)
    parser.add_argument("--cicm-ranking", type=Path, required=True)
    parser.add_argument("--cicm-heads", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main_cli())
