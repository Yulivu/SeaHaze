#!/usr/bin/env python3
"""Supplement 33 Section 2: Ji R=8 with four conditions in one run."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s20_common as s20
from scripts import s21_core, s24_d, s29_methods, s31_version, s33_common
from scripts import s22_f_run as f

MAX_NEW = 48
CONDITIONS = ("none", "CICM-extended-auto", "VS-inf", "OURS-auto")
KEY_TYPES = ("old", "new", "other")


def _capture_plain_attention(model, prepared, rules, cache):
    import torch

    old = sorted({int(value) for rule in rules for value in rule["action"]})
    new = sorted({int(value) for rule in rules for value in rule["update"]})
    if set(old) & set(new):
        raise ValueError("old and new attention spans overlap")
    assigned = [(index, index + 1) for index in sorted(set(old) | set(new))]
    other = s16._complement_spans(len(prepared["full_ids"]), assigned)
    spans = {
        "old": [(index, index + 1) for index in old],
        "new": [(index, index + 1) for index in new],
        "other": other,
    }
    s16.CTX.update(
        capture=True,
        capture_query_span=None,
        spans=spans,
        store={},
        bias=None,
        head_bias=None,
        sub_links=None,
        probe_links=None,
    )
    try:
        with torch.no_grad():
            model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=copy.deepcopy(cache),
                use_cache=False,
            )
        store = s16.CTX["store"]
        if not store:
            raise ValueError("plain attention capture produced no values")
        sums = torch.zeros(3, dtype=torch.float64)
        count = 0
        for value in store.values():
            sums += value[:, -1, :].double().sum(dim=0)
            count += value.shape[0]
        means = (sums / max(1, count)).tolist()
    finally:
        s16.CTX.update(capture=False, capture_query_span=None, spans=None, store=None)
    result = {}
    for index, name in enumerate(KEY_TYPES):
        result[f"{name}_before"] = float(means[index])
        result[f"{name}_after"] = float(means[index])
    return result


def _decode_plain(model, tokenizer, cache, prepared, eos):
    ids, _first, _record = f.link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        MAX_NEW,
        eos,
    )
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _decode_cicm(
    model, tokenizer, cache, prepared, rules, logit_store, eos, heads_per_layer
):
    import torch

    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    selected = {
        layer: set(range(heads_per_layer)) for layer in full_layers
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
    record = {}
    s16.CTX.update(
        head_bias=head_bias,
        bias=None,
        sub_links=None,
        probe_links=[s31_version.make_link(rule) for rule in rules],
        sub_record=record,
    )
    ids = []
    cache = copy.deepcopy(cache)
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
        s16.CTX.update(head_bias=None, probe_links=None, sub_record=None)
    return ids, tokenizer.decode(ids, skip_special_tokens=True), record


def _run_condition(
    *,
    model,
    tokenizer,
    prepared,
    rules,
    keep,
    query_kind,
    condition,
    cache,
    eos,
    freeze,
    heads_per_layer,
):
    if condition == "none":
        ids, reply = _decode_plain(model, tokenizer, cache, prepared, eos)
        attention = _capture_plain_attention(model, prepared, rules, cache)
        return ids, reply, attention
    if condition == "CICM-extended-auto":
        spans = s29_methods._capture_spans(prepared, rules)
        store = s29_methods._capture_logit_store(
            model,
            prepared,
            spans,
            prefix_cache=copy.deepcopy(cache),
        )
        ids, reply, record = _decode_cicm(
            model,
            tokenizer,
            cache,
            prepared,
            rules,
            store,
            eos,
            heads_per_layer,
        )
        return ids, reply, s33_common.attention_summary(record)
    if condition in {"VS-inf", "OURS-auto"}:
        ratio = math.inf if condition == "VS-inf" else math.exp(4)
        g = 1 if condition == "VS-inf" else int(freeze["g"])
        links = s31_version.substitution_links(rules, [ratio for _rule in rules])
        record = {}
        ids, reply = s31_version.generate_with_version(
            model,
            tokenizer,
            cache,
            prepared,
            links,
            g=g,
            max_new=MAX_NEW,
            eos=eos,
            record=record,
        )
        return ids, reply, s33_common.attention_summary(record)
    raise ValueError(f"unknown condition: {condition}")


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S33 multi-rule run requires CUDA_VISIBLE_DEVICES=1")
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    if freeze.get("version") != "method-freeze-v3":
        raise ValueError("S33 requires method-freeze-v3")
    if freeze.get("ours") != "VS-e4" or int(freeze.get("g", -1)) != 16:
        raise ValueError("S33 frozen OURS mismatch")
    records = [row for row in s20.read_jsonl(args.data) if int(row["r_count"]) == 8]
    if len(records) != 67:
        raise ValueError(f"expected 67 R=8 records, got {len(records)}")
    model, tokenizer, structure = f._load_runtime(args.model)
    heads_per_layer = int(structure["num_attention_heads"])
    if heads_per_layer != s29_methods.HEADS_PER_LAYER:
        raise ValueError("unexpected attention-head count")
    eos = s16._eos_ids(model, tokenizer)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    query_index = 0
    try:
        for record in records:
            rules, keep = f._rule_models(record)
            for query_kind, query in f._queries(record):
                query_index += 1
                prepared = f._prepare(
                    tokenizer,
                    record,
                    rules,
                    "none",
                    query,
                    False,
                )
                prepared_rules = s24_d._f_rules(prepared, record)
                cache = s21_core.read_prefix(model, prepared["prefix_ids"])
                try:
                    for condition in CONDITIONS:
                        path = rows_dir / f"{query_index - 1:03d}_{condition}.json"
                        if path.exists():
                            continue
                        ids, reply, attention = _run_condition(
                            model=model,
                            tokenizer=tokenizer,
                            prepared=prepared,
                            rules=prepared_rules,
                            keep=keep,
                            query_kind=query_kind,
                            condition=condition,
                            cache=cache,
                            eos=eos,
                            freeze=freeze,
                            heads_per_layer=heads_per_layer,
                        )
                        row = {
                            "item_id": (
                                f"F33|{record['base_id']}|{query_kind}"
                            ),
                            "base_id": record["base_id"],
                            "group": record["group"],
                            "query_kind": query_kind,
                            "condition": condition,
                            "checks": f._checks(
                                record, rules, keep, query_kind, reply
                            ),
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                            "attention": attention,
                        }
                        s33_common.save_json(path, row)
                finally:
                    del cache, prepared, prepared_rules
                if query_index % 20 == 0 or query_index == 201:
                    print(
                        json.dumps(
                            {
                                "phase": "S33_multi",
                                "completed_questions": query_index,
                                "total_questions": 201,
                                "physical_rows": len(list(rows_dir.glob("*.json"))),
                            }
                        ),
                        flush=True,
                    )
        rows = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(rows_dir.glob("*.json"))
        ]
        if len(rows) != 201 * len(CONDITIONS):
            raise ValueError(f"expected 804 rows, got {len(rows)}")
        merged = args.out / "responses_private.jsonl"
        with merged.open("w", encoding="utf-8") as handle:
            os.chmod(handle.name, 0o600)
            for row in rows:
                handle.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
        table = {}
        for condition in CONDITIONS:
            selected = [row for row in rows if row["condition"] == condition]
            revise = [
                row
                for row in selected
                if row["group"] == "revise" and row["query_kind"].startswith("target")
            ]
            revoke = [
                row
                for row in selected
                if row["group"] == "revoke" and row["query_kind"].startswith("target")
            ]
            keep_rows = [row for row in selected if row["query_kind"] == "keep"]
            table[condition] = {
                "revise_correct": sum(
                    bool(row["checks"]["target_correct"]) for row in revise
                ),
                "revise_n": len(revise),
                "revoke_correct": sum(
                    bool(row["checks"]["target_correct"]) for row in revoke
                ),
                "revoke_n": len(revoke),
                "keep_correct": sum(
                    bool(row["checks"]["keep_correct"]) for row in keep_rows
                ),
                "keep_n": len(keep_rows),
            }
        attention = defaultdict(list)
        for row in rows:
            if row.get("attention"):
                attention[row["condition"]].append(row["attention"])
        report = {
            "phase": "S33_multi_rule",
            "questions": 201,
            "physical_rows": len(rows),
            "conditions": list(CONDITIONS),
            "table": table,
            "attention": {
                condition: {
                    key: sum(value[key] for value in values) / len(values)
                    for key in s33_common.ATTENTION_KEYS
                }
                | {"items": len(values)}
                for condition, values in attention.items()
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
        s33_common.save_json(args.out / "s33_multi_metrics.json", report)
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
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
