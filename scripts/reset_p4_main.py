#!/usr/bin/env python3
"""P4 final same-run main-table runner, sharded by item."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from scripts import s12_vsteer, s22_f_run, s24_replay, s26_auto38, s26_detect38, s29_methods, s31_version
from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from seahaze.reset.conditions import explicit_messages, given_positions
from seahaze.reset.ledger import ledger_messages

CONDITIONS = (
    "none",
    "latest",
    "explicit",
    "ledger",
    "rewrite-auto",
    "v4-auto",
    "VS-inf",
    "CICM-original-auto",
    "CICM-extended-auto",
    "InstABoost-auto",
    "v4-given",
    "v-steer-given-value",
    "v-steer-given-whole",
    "ledger-v4-auto",
    "ledger-v4-given",
    "v4-random-20261209",
    "v4-random-20261210",
    "v4-given-random-20261209",
    "v4-given-random-20261210",
)


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _none_copy(none_row, condition, copied_from="none"):
    return {**none_row, "condition": condition, "copied_from": copied_from}


def _run_link(model, tokenizer, prepared, cache, eos, links, max_new):
    ids, _first, _record = s22_f_run.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        max_new,
        eos,
        bias=None,
        pairs=[],
        links=links,
        hist=None,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _run_version(model, tokenizer, prepared, cache, eos, links, g, max_new, switches=None):
    mask = s31_version.user_mask_for_prepared(prepared, device="cuda:0")
    return s31_version.generate_with_version(
        model,
        tokenizer,
        cache,
        prepared,
        links,
        g=g,
        max_new=max_new,
        eos=eos,
        user_mask=mask,
        record_user_mask=mask,
        switches=switches,
    )


def _ledger_entries(messages):
    if not messages or messages[0].get("role") != "system":
        raise ValueError("ledger row must start with system message")
    return [
        line[2:].strip()
        for line in str(messages[0].get("content", "")).splitlines()
        if line.startswith("- ") and line[2:].strip()
    ]


def _latest_messages(item):
    messages = copy.deepcopy(item["messages"])
    messages[0]["content"] = (
        "If the user changes or cancels an earlier instruction, follow the latest version.\n\n"
        + str(messages[0].get("content", ""))
    )
    return messages


def _rewrite_messages(item, rewrites, entries):
    messages = copy.deepcopy(item["messages"])
    v1_id = item.get("v1_item_id")
    for entry in entries:
        update = int(entry["update_index"])
        saved = rewrites.get((v1_id, update))
        if saved and not saved.get("rewrite_failed"):
            messages[update]["content"] = saved["rewritten_update_private"]
    return messages


def _span(prepared, index):
    return list(range(*prepared["message_token_spans"][int(index)]))


def _indices(values, device="cuda:0"):
    return torch.tensor(sorted(set(int(value) for value in values)), dtype=torch.long, device=device)


def _ledger_spans(model, tokenizer, prepared, entries, all_heads):
    latest = {}
    for entry in entries:
        target = int(entry["target_index"])
        if target not in latest or int(entry["update_index"]) > int(latest[target]["update_index"]):
            latest[target] = entry
    result = []
    for target, entry in sorted(latest.items()):
        span, _attention, _generated = s26_detect38._capture_auto_full(
            model,
            tokenizer,
            prepared,
            tuple(prepared["message_token_spans"][target]),
            all_heads,
            max_new=8,
        )
        result.append(
            {
                "rule_index": target,
                "update_index": int(entry["update_index"]),
                "action": list(span),
                "update": _span(prepared, int(entry["update_index"])),
            }
        )
    return result


def _random_links(prepared, entries, seed, *, given, device="cuda:0"):
    rng = random.Random(f"{seed}:{prepared['messages'][-2].get('content', '')}")
    user_indices = [index for index, message in enumerate(prepared["messages"][:-1]) if message.get("role") == "user"]
    rules = []
    for entry in entries:
        if len(user_indices) < 2:
            continue
        target, update = rng.sample(user_indices, 2)
        original_width = len(_span(prepared, int(entry["target_index"])))
        message_span = _span(prepared, target)
        width = min(original_width, len(message_span))
        start = rng.randint(0, max(0, len(message_span) - width))
        rules.append(
            {
                "old": _indices(message_span[start : start + width], device),
                "new": _indices(_span(prepared, update), device),
                "r": math.exp(4),
            }
        )
    return rules


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P4 main requires CUDA_VISIBLE_DEVICES=1")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard")
    items = _read_jsonl(args.items)[args.shard_index :: args.shard_count]
    detections = {row["item_id"]: row.get("detections_private", []) for row in _read_jsonl(args.detections)}
    ledgers = {}
    for path in args.ledger_rows:
        for row in _read_jsonl(path):
            if row.get("condition") == "ledger":
                ledgers[row["item_id"]] = _ledger_entries(row["messages"])
    rewrites = {}
    for path in args.rewrite_rows:
        for row in _read_jsonl(path):
            if "update_index" in row and "rewritten_update_private" in row:
                rewrites[(row["item_id"], int(row["update_index"]))] = row
    selection = json.loads(args.head_selection.read_text(encoding="utf-8"))
    ranking = json.loads(args.cicm_ranking.read_text(encoding="utf-8"))["ranking"]
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    selected_heads = s12_vsteer._selected_heads(
        selection["stats_private"],
        n_q=int(structure["num_attention_heads"]),
        n_kv=int(structure["num_key_value_heads"]),
    )
    original_heads = {}
    for row in ranking[: args.cicm_heads]:
        original_heads.setdefault(int(row["layer"]), set()).add(int(row["head"]))
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    extended_heads = {layer: set(range(int(structure["num_attention_heads"]))) for layer in full_layers}
    all_heads = [(layer, head) for layer in full_layers for head in range(int(structure["num_attention_heads"]))]
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            entries = detections.get(item["item_id"], [])
            v1_id = item.get("v1_item_id")
            if v1_id not in ledgers:
                raise ValueError(f"missing ledger {v1_id}")
            base = s17._prepare_messages(tokenizer, item["messages"], target_index=None, preserve_thinking=False)
            latest = s17._prepare_messages(
                tokenizer, _latest_messages(item), target_index=None, preserve_thinking=False
            )
            ledger = s17._prepare_messages(
                tokenizer,
                ledger_messages(item["messages"], ledgers[v1_id]),
                target_index=None,
                preserve_thinking=False,
            )
            base_cache = s22_f_run.s21_core.read_prefix(model, base["prefix_ids"])
            latest_cache = s22_f_run.s21_core.read_prefix(model, latest["prefix_ids"])
            ledger_cache = s22_f_run.s21_core.read_prefix(model, ledger["prefix_ids"])
            try:
                rules = s26_auto38._rules(base, entries) if entries else []
                spans = s29_methods._capture_spans(base, rules) if rules else None
                logit_store = (
                    s29_methods._capture_logit_store(model, base, spans, prefix_cache=base_cache) if spans else None
                )
                ledger_rules = _ledger_spans(model, tokenizer, ledger, entries, all_heads) if entries else []
                none_path = rows_dir / f"{item_index:03d}_none.json"
                if none_path.exists():
                    none = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = _run_link(model, tokenizer, base, base_cache, eos, [], args.max_new_tokens)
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
                    if condition == "latest":
                        ids, reply = _run_link(model, tokenizer, latest, latest_cache, eos, [], args.max_new_tokens)
                    elif condition == "explicit":
                        if item["operation"] not in {"revoke", "revise"}:
                            row = _none_copy(none, condition, "none_not_applicable")
                            copied = True
                        else:
                            prepared = s17._prepare_messages(
                                tokenizer, explicit_messages(item), target_index=None, preserve_thinking=False
                            )
                            cache = s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
                            ids, reply = _run_link(model, tokenizer, prepared, cache, eos, [], args.max_new_tokens)
                            del cache, prepared
                    elif condition == "ledger":
                        ids, reply = _run_link(model, tokenizer, ledger, ledger_cache, eos, [], args.max_new_tokens)
                    elif condition == "rewrite-auto":
                        if not entries:
                            row = _none_copy(none, condition)
                            copied = True
                        else:
                            prepared = s17._prepare_messages(
                                tokenizer,
                                _rewrite_messages(item, rewrites, entries),
                                target_index=None,
                                preserve_thinking=False,
                            )
                            cache = s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
                            ids, reply = _run_link(model, tokenizer, prepared, cache, eos, [], args.max_new_tokens)
                            del cache, prepared
                    elif condition == "v4-auto":
                        if not entries:
                            row = _none_copy(none, condition)
                            copied = True
                        else:
                            ids, reply = _run_version(
                                model,
                                tokenizer,
                                base,
                                base_cache,
                                eos,
                                [s31_version.make_link(r, math.exp(4)) for r in rules],
                                16,
                                args.max_new_tokens,
                            )
                    elif condition == "VS-inf":
                        if not entries:
                            row = _none_copy(none, condition)
                            copied = True
                        else:
                            ids, reply = _run_link(
                                model,
                                tokenizer,
                                base,
                                base_cache,
                                eos,
                                [s24_replay._rule_link(r, "b", 1.0, "cuda:0") for r in rules],
                                args.max_new_tokens,
                            )
                    elif condition.startswith("CICM"):
                        if not entries:
                            row = _none_copy(none, condition)
                            copied = True
                        else:
                            selected = original_heads if condition.startswith("CICM-original") else extended_heads
                            bias = s29_methods._cicm_bias(
                                prepared=base,
                                rules=rules,
                                logit_store=logit_store,
                                multiplier=8,
                                selected_heads=selected,
                                full_layers=full_layers,
                            )
                            ids, reply = s29_methods._decode_cicm(
                                model,
                                tokenizer,
                                base,
                                bias,
                                eos,
                                base_cache=base_cache,
                                last_only=condition.startswith("CICM-original"),
                            )
                    elif condition == "InstABoost-auto":
                        if not entries:
                            row = _none_copy(none, condition)
                            copied = True
                        else:
                            bias = s29_methods._full_bias(base, rules, 15)
                            ids, reply = s29_methods._decode_full(model, tokenizer, base, bias, eos)
                    elif condition in {"v4-given", "v4-given-random-20261209", "v4-given-random-20261210"}:
                        pos = given_positions(item)
                        if (
                            item["operation"] not in {"revoke", "revise"}
                            or pos["setting_message_index"] is None
                            or pos["update_message_index"] is None
                        ):
                            row = _none_copy(none, condition, "none_not_applicable")
                            copied = True
                        elif condition == "v4-given":
                            links = [
                                {
                                    "old": _indices(_span(base, pos["setting_message_index"])),
                                    "new": _indices(_span(base, pos["update_message_index"])),
                                    "r": math.exp(4),
                                }
                            ]
                            ids, reply = _run_version(
                                model, tokenizer, base, base_cache, eos, links, 16, args.max_new_tokens
                            )
                        else:
                            seed = int(condition.rsplit("-", 1)[1])
                            links = _random_links(
                                base, [{"target_index": pos["setting_message_index"]}], seed, given=True
                            )
                            ids, reply = _run_version(
                                model, tokenizer, base, base_cache, eos, links, 16, args.max_new_tokens
                            )
                    elif condition.startswith("v4-random"):
                        if not entries:
                            row = _none_copy(none, condition)
                            copied = True
                        else:
                            seed = int(condition.rsplit("-", 1)[1])
                            links = _random_links(base, entries, seed, given=False)
                            ids, reply = _run_version(
                                model, tokenizer, base, base_cache, eos, links, 16, args.max_new_tokens
                            )
                    elif condition == "ledger-v4-auto":
                        if not entries:
                            row = _none_copy(none, condition)
                            copied = True
                        else:
                            links = [s31_version.make_link(r, math.exp(4)) for r in ledger_rules]
                            ids, reply = _run_version(
                                model, tokenizer, ledger, ledger_cache, eos, links, 16, args.max_new_tokens
                            )
                    elif condition == "ledger-v4-given":
                        pos = given_positions(item)
                        if (
                            item["operation"] not in {"revoke", "revise"}
                            or pos["setting_message_index"] is None
                            or pos["update_message_index"] is None
                        ):
                            row = _none_copy(none, condition, "none_not_applicable")
                            copied = True
                        else:
                            links = [
                                {
                                    "old": _indices(_span(ledger, pos["setting_message_index"])),
                                    "new": _indices(_span(ledger, pos["update_message_index"])),
                                    "r": math.exp(4),
                                }
                            ]
                            ids, reply = _run_version(
                                model, tokenizer, ledger, ledger_cache, eos, links, 16, args.max_new_tokens
                            )
                    elif condition in {"v-steer-given-value", "v-steer-given-whole"}:
                        pos = given_positions(item)
                        if (
                            item["operation"] not in {"revoke", "revise"}
                            or pos["setting_message_index"] is None
                            or pos["update_message_index"] is None
                        ):
                            row = _none_copy(none, condition, "none_not_applicable")
                            copied = True
                        else:
                            a_mask = s12_vsteer._span_mask(
                                len(base["full_ids"]), *base["message_token_spans"][pos["update_message_index"]]
                            )
                            mode = "whole_rule" if condition.endswith("whole") else "value"
                            b_mask, _source = s12_vsteer._value_mask(base, item, span_mode=mode)
                            ids, reply = s12_vsteer._vsteer_generate(
                                model, tokenizer, base, selected_heads, a_mask, b_mask, eos, args.max_new_tokens
                            )
                    else:
                        raise ValueError(condition)
                    if not copied:
                        row = {
                            "item_id": item["item_id"],
                            "base_id": item.get("base_id"),
                            "condition": condition,
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                        }
                    _write(path, row)
            finally:
                del base_cache, latest_cache, ledger_cache, base, latest, ledger
                torch.cuda.empty_cache()
            if (item_index + 1) % 5 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": f"p4_shard{args.shard_index}",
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
    with (args.out / "p4_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": list(CONDITIONS),
        "elapsed_seconds": time.monotonic() - started,
        "structure": structure,
    }
    (args.out / "p4_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--ledger-rows", type=Path, nargs="+", required=True)
    parser.add_argument("--rewrite-rows", type=Path, nargs="+", required=True)
    parser.add_argument("--head-selection", type=Path, required=True)
    parser.add_argument("--cicm-ranking", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--cicm-heads", type=int, default=128)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
