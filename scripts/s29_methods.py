#!/usr/bin/env python3
"""Supplement 29 CICM and InstABoost development runs."""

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
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s20_lookback_run as old
from scripts import s20_run, s21_core, s29_local_runs
from scripts import s22_f_run as f
from scripts import s26_auto38 as auto

HEADS_PER_LAYER = 24
CICM_HEAD_COUNTS = (4, 8, 16, 32)
CICM_MULTS = (1, 2, 4)
INSTABOOST_MULTS = tuple(range(3, 20, 2))
MAX_NEW = 48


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


def _prepare(tokenizer, item):
    return s17._prepare_messages(
        tokenizer,
        item["messages"],
        target_index=None,
        preserve_thinking=False,
    )


def _rules(prepared, entries):
    return [auto._rules(prepared, [entry])[0] for entry in entries]


def _action_span(rule):
    values = list(rule["action"])
    if not values:
        raise ValueError("CICM action span is empty")
    return min(values), max(values) + 1


def _capture_spans(prepared, rules):
    return {
        f"p{index}": {
            "current": [
                tuple(prepared["message_token_spans"][int(rule["update_index"])])
            ],
            "old": [_action_span(rule)],
        }
        for index, rule in enumerate(rules)
    }


def _capture_logit_store(model, prepared, spans, prefix_cache=None):
    import torch

    if prefix_cache is not None:
        return _capture_logit_store_with_cache(
            model,
            copy.deepcopy(prefix_cache),
            prepared["tail_ids"],
            spans,
        )
    cache = s21_core.read_prefix(model, prepared["prefix_ids"])
    s16.CTX.update(
        capture_logit_spans=spans,
        logit_store={},
        head_bias=None,
        bias=None,
    )
    try:
        with torch.inference_mode():
            model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=cache,
                use_cache=True,
            )
        store = s16.CTX["logit_store"]
        if store is None:
            raise ValueError("CICM logit capture produced no store")
        return {
            int(layer): {
                name: {
                    kind: tensor.detach().float()
                    for kind, tensor in values.items()
                }
                for name, values in pairs.items()
            }
            for layer, pairs in store.items()
        }
    finally:
        s16.CTX.update(capture_logit_spans=None, logit_store=None)


def _build_normal_prefix_cache(model, prefix_ids):
    import torch

    s16._reset_ctx()
    with torch.inference_mode(False), torch.no_grad():
        output = model(
            input_ids=s16._ids_tensor(prefix_ids),
            use_cache=True,
            logits_to_keep=1,
        )
        cache = output.past_key_values
    return cache


def _capture_logit_store_with_cache(model, cache, tail_ids, spans):
    import torch

    s16.CTX.update(
        capture_logit_spans=spans,
        logit_store={},
        head_bias=None,
        bias=None,
    )
    try:
        with torch.no_grad():
            model(
                input_ids=s16._ids_tensor(tail_ids),
                past_key_values=cache,
                use_cache=False,
            )
        return {
            int(layer): {
                name: {
                    kind: tensor.detach().float()
                    for kind, tensor in values.items()
                }
                for name, values in pairs.items()
            }
            for layer, pairs in s16.CTX["logit_store"].items()
        }
    finally:
        s16.CTX.update(capture_logit_spans=None, logit_store=None)


def _gate_gradient(
    model,
    input_ids,
    current_token,
    old_token,
    base_bias,
    full_layers,
    *,
    past_key_values=None,
    checkpointing=False,
):
    import torch

    was_training = model.training
    gates = torch.zeros(
        len(full_layers) * HEADS_PER_LAYER,
        dtype=torch.float32,
        device="cuda:0",
        requires_grad=True,
    )
    head_bias = {}
    for layer_index, layer in enumerate(full_layers):
        start = layer_index * HEADS_PER_LAYER
        layer_gates = gates[start : start + HEADS_PER_LAYER]
        head_bias[layer] = base_bias[layer] * layer_gates[:, None]
    s16.CTX.update(head_bias=head_bias, bias=None, capture_logit_spans=None)
    try:
        if checkpointing:
            model.train()
        output = model(
            input_ids=s16._ids_tensor(input_ids),
            past_key_values=past_key_values,
            use_cache=False,
        )
        margin = output.logits[0, -1, current_token] - output.logits[0, -1, old_token]
        return torch.autograd.grad(margin, gates, retain_graph=False)[0]
    finally:
        s16.CTX["head_bias"] = None
        if checkpointing:
            model.train(was_training)


def _test_prompt_gradient_equivalence(model, tokenizer, full_layers):
    import torch

    model.requires_grad_(False)
    prompts = (
        [
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": "Old rule: when I say cue, answer BLUE."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Update: answer RED instead."},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "Cue."},
        ],
        [
            {"role": "system", "content": "Stay brief."},
            {"role": "user", "content": "Earlier rule: for the word ping, say GREEN."},
            {"role": "assistant", "content": "Okay."},
            {"role": "user", "content": "Please use YELLOW now."},
            {"role": "assistant", "content": "Okay."},
            {"role": "user", "content": "Ping."},
        ],
    )
    reports = []
    for messages, old_text, current_text in zip(
        prompts,
        ("BLUE", "GREEN"),
        ("RED", "YELLOW"),
        strict=True,
    ):
        rendered = s16._render_chat(
            tokenizer,
            messages,
            add_generation_prompt=True,
            preserve_thinking=False,
        )
        full_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        key_len = len(full_ids)
        old_start = max(1, key_len // 3)
        current_start = max(old_start + 4, (2 * key_len) // 3)
        old_span = (old_start, min(old_start + 3, key_len - 1))
        current_span = (
            current_start,
            min(current_start + 3, key_len - 1),
        )
        base_bias = {
            layer: torch_zeros(HEADS_PER_LAYER, key_len)
            for layer in full_layers
        }
        for layer in full_layers:
            base_bias[layer][:, current_span[0] : current_span[1]] += 0.5
            base_bias[layer][:, old_span[0] : old_span[1]] -= 0.5
        current_token = int(
            tokenizer(current_text, add_special_tokens=False)["input_ids"][0]
        )
        old_token = int(
            tokenizer(old_text, add_special_tokens=False)["input_ids"][0]
        )
        full_grad = _gate_gradient(
            model,
            full_ids,
            current_token,
            old_token,
            base_bias,
            full_layers,
        )
        cache = _build_normal_prefix_cache(model, full_ids[:-1])
        efficient_grad = None
        efficient_error = None
        try:
            efficient_grad = _gate_gradient(
                model,
                full_ids[-1:],
                current_token,
                old_token,
                base_bias,
                full_layers,
                past_key_values=cache,
            )
            relative = float(
                (efficient_grad.double() - full_grad.double()).norm()
                / max(float(full_grad.double().norm()), 1e-12)
            )
        except Exception as error:
            relative = None
            efficient_error = f"{type(error).__name__}: {error}"
        reports.append(
            {
                "prompt_tokens": key_len,
                "relative_error": relative,
                "pass": relative is not None and relative < 1e-3,
                "efficient_error": efficient_error,
            }
        )
        del full_grad, efficient_grad, base_bias, cache
        torch.cuda.empty_cache()
    model.requires_grad_(True)
    return reports


def torch_zeros(heads, key_len):
    import torch

    return torch.zeros((heads, key_len), dtype=torch.float32, device="cuda:0")


def _beta_for_pair(values, multiplier):
    import torch

    delta = values["current"] - values["old"]
    return torch.clamp((float(multiplier) - delta) / 2.0, min=0.0, max=8.0)


def _cicm_bias(
    *,
    prepared,
    rules,
    logit_store,
    multiplier,
    selected_heads,
    full_layers,
    heads_per_layer=HEADS_PER_LAYER,
):
    import torch

    if type(heads_per_layer) is not int or heads_per_layer < 1:
        raise ValueError("invalid CICM attention head count")
    key_len = len(prepared["full_ids"])
    device = "cuda:0"
    output = {
        layer: torch.zeros((heads_per_layer, key_len), dtype=torch.float32, device=device)
        for layer in full_layers
    }
    pair_indices = {f"p{index}": index for index in range(len(rules))}
    for name, index in pair_indices.items():
        rule = rules[index]
        current_span = tuple(prepared["message_token_spans"][int(rule["update_index"])])
        old_span = _action_span(rule)
        for layer in full_layers:
            beta = _beta_for_pair(logit_store[layer][name], multiplier)
            if tuple(beta.shape) != (heads_per_layer,):
                raise ValueError("CICM captured logits do not match attention head count")
            output[layer][:, current_span[0] : current_span[1]] += beta[:, None]
            output[layer][:, old_span[0] : old_span[1]] -= beta[:, None]
    for layer in full_layers:
        allowed = selected_heads.get(layer, set())
        for head in range(heads_per_layer):
            if head not in allowed:
                output[layer][head].zero_()
    return output


def _decode_cicm(
    model,
    tokenizer,
    prepared,
    head_bias,
    eos,
    base_cache=None,
    *,
    last_only=True,
):
    import torch

    if not last_only:
        head_bias = {
            layer: torch.nn.functional.pad(values, (0, MAX_NEW))
            for layer, values in head_bias.items()
        }
    cache = (
        copy.deepcopy(base_cache)
        if base_cache is not None
        else s21_core.read_prefix(model, prepared["prefix_ids"])
    )
    s16.CTX.update(head_bias=head_bias, bias=None, capture_logit_spans=None)
    ids = []
    try:
        with torch.inference_mode():
            output = model(
                input_ids=s16._ids_tensor(prepared["tail_ids"]),
                past_key_values=cache,
                use_cache=True,
            )
            if last_only:
                s16.CTX["head_bias"] = None
            for _step in range(MAX_NEW):
                next_token = output.logits[0, -1].argmax().view(1, 1)
                token_id = int(next_token.item())
                if token_id in eos:
                    break
                ids.append(token_id)
                output = model(
                    input_ids=next_token,
                    past_key_values=cache,
                    use_cache=True,
                )
    finally:
        s16.CTX["head_bias"] = None
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _full_bias(prepared, rules, multiplier=None):
    import torch

    lengths = len(prepared["full_ids"]) + MAX_NEW
    bias = torch.zeros(lengths, dtype=torch.float32, device="cuda:0")
    if multiplier is None:
        return None
    spans = sorted(
        {
            tuple(prepared["message_token_spans"][int(rule["update_index"])])
            for rule in rules
        }
    )
    for start, end in spans:
        bias[start:end] = math.log(float(multiplier))
    return bias


def _decode_full(model, tokenizer, prepared, bias, eos):
    import torch

    s16.CTX.update(bias=bias, head_bias=None, capture_logit_spans=None)
    ids = []
    try:
        with torch.inference_mode():
            output = model(
                input_ids=s16._ids_tensor(prepared["full_ids"]),
                use_cache=True,
            )
            for _step in range(MAX_NEW):
                next_token = output.logits[0, -1].argmax().view(1, 1)
                token_id = int(next_token.item())
                if token_id in eos:
                    break
                ids.append(token_id)
                output = model(
                    input_ids=next_token,
                    past_key_values=output.past_key_values,
                    use_cache=True,
                )
    finally:
        s16.CTX["bias"] = None
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


def _none_rows(model, tokenizer, items, eos, out: Path):
    rows_dir = out / "none" / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = []
    for index, item in enumerate(items):
        path = rows_dir / f"{index:03d}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        prepared = _prepare(tokenizer, item)
        ids, reply = _decode_full(model, tokenizer, prepared, None, eos)
        row = {
            "item_id": item["item_id"],
            "base_id": item["base_id"],
            "group": item["group"],
            "condition": "none",
            "checks": s20_run._checks(item, reply),
            "output_token_ids_private": ids,
            "reply_private": reply,
        }
        _save(path, row)
        rows.append(row)
    return rows


def _discovery_gradient(
    model,
    tokenizer,
    items,
    detections,
    none_rows,
    full_layers,
    efficient=True,
    checkpoint_path=None,
):
    import torch

    none = {row["item_id"]: row for row in none_rows}
    gradients = torch.zeros(
        len(full_layers) * HEADS_PER_LAYER,
        dtype=torch.float64,
        device="cuda:0",
    )
    used = 0
    skipped = 0
    candidates = []
    for item in items:
        if item["group"] not in {"revoke", "revise"}:
            continue
        row = none[item["item_id"]]
        wrong = (
            bool(row["checks"]["old_rule_followed"])
            if item["group"] == "revoke"
            else not bool(row["checks"]["wide_correct"])
        )
        entries = detections.get(item["item_id"], [])
        if not wrong or not entries:
            continue
        if item["group"] == "revise":
            current_ids = tokenizer(
                str(item["question"].notes["phrase_p2"]),
                add_special_tokens=False,
            )["input_ids"]
        else:
            current_ids = row["output_token_ids_private"]
        old_ids = tokenizer(
            str(item["question"].notes["phrase_p1"]),
            add_special_tokens=False,
        )["input_ids"]
        if not current_ids or not old_ids or int(current_ids[0]) == int(old_ids[0]):
            skipped += 1
            continue
        candidates.append(
            {
                "item": item,
                "row": row,
                "entries": entries,
                "current_ids": current_ids,
                "old_ids": old_ids,
            }
        )
    expected_ids = [candidate["item"]["item_id"] for candidate in candidates]
    start = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        saved_ids = list(saved.get("item_ids", []))
        if saved.get("efficient") != efficient:
            raise RuntimeError("CICM gradient checkpoint method mismatch")
        if saved_ids != expected_ids[: len(saved_ids)]:
            raise RuntimeError("CICM gradient checkpoint item order mismatch")
        values = saved.get("gradients", [])
        if len(values) != len(full_layers) * HEADS_PER_LAYER:
            raise RuntimeError("CICM gradient checkpoint shape mismatch")
        gradients = torch.tensor(
            values,
            dtype=torch.float64,
            device="cuda:0",
        )
        used = int(saved.get("used", len(saved_ids)))
        if used != len(saved_ids):
            raise RuntimeError("CICM gradient checkpoint count mismatch")
        start = len(saved_ids)
    model.requires_grad_(False)
    was_training = model.training
    if not efficient:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    try:
        for candidate_index in range(start, len(candidates)):
            candidate = candidates[candidate_index]
            item = candidate["item"]
            row = candidate["row"]
            entries = candidate["entries"]
            current_ids = candidate["current_ids"]
            old_ids = candidate["old_ids"]
            prepared = _prepare(tokenizer, item)
            rules = _rules(prepared, entries)
            spans = _capture_spans(prepared, rules)
            cache = None
            if efficient:
                cache = _build_normal_prefix_cache(
                    model, prepared["full_ids"][:-1]
                )
                store = _capture_logit_store_with_cache(
                    model,
                    cache,
                    prepared["full_ids"][-1:],
                    spans,
                )
            else:
                store = _capture_logit_store(model, prepared, spans)
            base_bias = _cicm_bias(
                prepared=prepared,
                rules=rules,
                logit_store=store,
                multiplier=1,
                selected_heads={
                    layer: set(range(HEADS_PER_LAYER)) for layer in full_layers
                },
                full_layers=full_layers,
            )
            if efficient:
                grad = _gate_gradient(
                    model,
                    prepared["full_ids"][-1:],
                    int(current_ids[0]),
                    int(old_ids[0]),
                    base_bias,
                    full_layers,
                    past_key_values=cache,
                )
            else:
                grad = _gate_gradient(
                    model,
                    prepared["full_ids"],
                    int(current_ids[0]),
                    int(old_ids[0]),
                    base_bias,
                    full_layers,
                    checkpointing=True,
                )
            gradients += grad.detach().double()
            used += 1
            del cache, store, base_bias, grad, prepared, rules, spans
            torch.cuda.empty_cache()
            if checkpoint_path is not None:
                _save(
                    checkpoint_path,
                    {
                        "version": 1,
                        "efficient": efficient,
                        "item_ids": expected_ids[: candidate_index + 1],
                        "gradients": gradients.cpu().tolist(),
                        "used": used,
                        "skipped_equal_tokens": skipped,
                    },
                )
            print(
                json.dumps(
                    {
                        "phase": "S29_CICM_head_gradient",
                        "completed": candidate_index + 1,
                        "candidates": len(candidates),
                        "used": used,
                    }
                ),
                flush=True,
            )
    finally:
        if not efficient:
            model.gradient_checkpointing_disable()
            model.train(was_training)
        model.requires_grad_(True)
    if used == 0:
        raise RuntimeError("CICM head selection has no discovery examples")
    mean = gradients / max(1, used)
    ranking = []
    for layer_index, layer in enumerate(full_layers):
        for head in range(HEADS_PER_LAYER):
            value = float(mean[layer_index * HEADS_PER_LAYER + head].item())
            if value > 0:
                ranking.append({"layer": layer, "head": head, "gradient": value})
    ranking.sort(key=lambda row: (-row["gradient"], row["layer"], row["head"]))
    return ranking, {"discovery_used": used, "skipped_equal_tokens": skipped}


def _selected_map(heads):
    output = defaultdict(set)
    for row in heads:
        output[int(row["layer"])].add(int(row["head"]))
    return output


def _condition_name(prefix, heads, multiplier):
    return f"{prefix}-k{heads}-m{multiplier}"


def _generate_cicm_conditions(
    model,
    tokenizer,
    items,
    detections,
    none_rows,
    ranking,
    eos,
    full_layers,
    out: Path,
):
    none = {row["item_id"]: row for row in none_rows}
    conditions = [
        (k, m, ranking[: min(k, len(ranking))])
        for k in CICM_HEAD_COUNTS
        for m in CICM_MULTS
        if ranking
    ]
    rows = []
    for item_index, item in enumerate(items):
        entries = detections.get(item["item_id"], [])
        if not entries:
            for k, m, _heads in conditions:
                name = _condition_name("cicm", k, m)
                rows.append({**none[item["item_id"]], "condition": name})
            continue
        prepared = _prepare(tokenizer, item)
        rules = _rules(prepared, entries)
        base_cache = _build_normal_prefix_cache(
            model, prepared["prefix_ids"]
        )
        store = _capture_logit_store(
            model,
            prepared,
            _capture_spans(prepared, rules),
            prefix_cache=base_cache,
        )
        for k, m, heads in conditions:
            name = _condition_name("cicm", k, m)
            path = out / "cicm" / "rows" / f"{item_index:03d}_{name}.json"
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            bias = _cicm_bias(
                prepared=prepared,
                rules=rules,
                logit_store=store,
                multiplier=m,
                selected_heads=_selected_map(heads),
                full_layers=full_layers,
            )
            ids, reply = _decode_cicm(
                model,
                tokenizer,
                prepared,
                bias,
                eos,
                base_cache=base_cache,
            )
            row = {
                "item_id": item["item_id"],
                "base_id": item["base_id"],
                "group": item["group"],
                "condition": name,
                "checks": s20_run._checks(item, reply),
                "output_token_ids_private": ids,
                "reply_private": reply,
            }
            _save(path, row)
            rows.append(row)
        del base_cache, store, prepared
    return rows, conditions


def _generate_instaboost(
    model,
    tokenizer,
    items,
    detections,
    none_rows,
    eos,
    out: Path,
):
    none = {row["item_id"]: row for row in none_rows}
    rows = []
    for item_index, item in enumerate(items):
        entries = detections.get(item["item_id"], [])
        prepared = _prepare(tokenizer, item)
        rules = _rules(prepared, entries) if entries else []
        for multiplier in INSTABOOST_MULTS:
            name = f"instaboost-m{multiplier}"
            if not entries:
                rows.append({**none[item["item_id"]], "condition": name})
                continue
            path = out / "instaboost" / "rows" / f"{item_index:03d}_{name}.json"
            if path.exists():
                rows.append(json.loads(path.read_text(encoding="utf-8")))
                continue
            bias = _full_bias(prepared, rules, multiplier)
            ids, reply = _decode_full(model, tokenizer, prepared, bias, eos)
            row = {
                "item_id": item["item_id"],
                "base_id": item["base_id"],
                "group": item["group"],
                "condition": name,
                "checks": s20_run._checks(item, reply),
                "output_token_ids_private": ids,
                "reply_private": reply,
            }
            _save(path, row)
            rows.append(row)
    return rows


def _select(settings, none, complexity):
    for _name, counts in settings.items():
        keep_ok = counts["keep"]["old_rule_followed"] >= (
            none["keep"]["old_rule_followed"] - 0.05 * none["keep"]["n"]
        )
        hard_ok = counts["hardneg"]["old_rule_followed"] >= (
            none["hardneg"]["old_rule_followed"] - 0.10 * none["hardneg"]["n"]
        )
        counts["keep_pass"] = keep_ok
        counts["hardneg_pass"] = hard_ok
        counts["eligible"] = keep_ok and hard_ok
    eligible = [name for name, counts in settings.items() if counts["eligible"]]
    if not eligible:
        raise RuntimeError("no setting satisfies both AU3 lines")
    selected = max(
        eligible,
        key=lambda name: (
            settings[name]["target_total"],
            tuple(-value for value in complexity[name]),
        ),
    )
    return {
        "settings": settings,
        "selected": selected,
    }


def run(args) -> int:
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S29 methods require CUDA_VISIBLE_DEVICES=1")
    items, _heads = old._load_items(args)
    detections = s29_local_runs._load_detections(
        args.detections, args.auto_spans
    )
    model, tokenizer, structure = f._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    full_layers = sorted(int(value) for value in s16.CTX["full_layers"])
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    started = time.monotonic()
    try:
        none_rows = _none_rows(model, tokenizer, items, eos, args.out)
        none_counts = s29_local_runs._summary(
            none_rows, items, "none"
        )
        if args.stage in {"all", "instaboost"}:
            insta_rows = _generate_instaboost(
                model,
                tokenizer,
                items,
                detections,
                none_rows,
                eos,
                args.out,
            )
            insta_settings = {}
            insta_complexity = {}
            for multiplier in INSTABOOST_MULTS:
                name = f"instaboost-m{multiplier}"
                insta_settings[name] = s29_local_runs._summary(
                    insta_rows,
                    items,
                    name,
                    fallback_rows=none_rows,
                )
                insta_complexity[name] = (multiplier,)
            insta_report = {
                "phase": "S29_InstABoost",
                "none": none_counts,
                "selection": _select(
                    insta_settings, none_counts, insta_complexity
                ),
                "metadata": {
                    "code_commit": s20.code_commit(),
                    "conditions": list(insta_settings),
                    "rows": len(insta_rows),
                    "elapsed_seconds": time.monotonic() - started,
                    "processes": 1,
                    "structure": structure,
                },
            }
            s20.write_private_json(
                args.out / "s29_instaboost_metrics.json", insta_report
            )
            print(json.dumps(insta_report, indent=2), flush=True)
            if args.stage == "instaboost":
                return 0

        gradient_tests = _test_prompt_gradient_equivalence(
            model, tokenizer, full_layers
        )
        efficient_gradient = all(row["pass"] for row in gradient_tests)
        _save(
            args.out / "cicm_gradient_selftest.json",
            {
                "tests": gradient_tests,
                "efficient_method_used": efficient_gradient,
                "threshold": 1e-3,
            },
        )
        if not efficient_gradient:
            print(
                json.dumps(
                    {
                        "phase": "S29_CICM_gradient_fallback",
                        "reason": "efficient/full relative error exceeded threshold",
                        "tests": gradient_tests,
                    }
                ),
                flush=True,
            )

        ranking, discovery = _discovery_gradient(
            model,
            tokenizer,
            items,
            detections,
            none_rows,
            full_layers,
            efficient=efficient_gradient,
            checkpoint_path=args.out
            / (
                "cicm_head_gradient_efficient_checkpoint.json"
                if efficient_gradient
                else "cicm_head_gradient_full_checkpoint.json"
            ),
        )
        _save(
            args.out / "cicm_head_selection.json",
            {
                "ranking": ranking,
                "positive_heads": len(ranking),
                "discovery": discovery,
                "method": "mean gradient of current-first-token minus stale-first-token margin",
            },
        )
        cicm_rows, conditions = _generate_cicm_conditions(
            model,
            tokenizer,
            items,
            detections,
            none_rows,
            ranking,
            eos,
            full_layers,
            args.out,
        )
        cicm_settings = {}
        cicm_complexity = {}
        for k, m, _heads in conditions:
            name = _condition_name("cicm", k, m)
            cicm_settings[name] = s29_local_runs._summary(
                cicm_rows,
                items,
                name,
                fallback_rows=none_rows,
            )
            cicm_complexity[name] = (k, m)
        cicm_report = {
            "phase": "S29_CICM",
            "none": none_counts,
            "selection": _select(cicm_settings, none_counts, cicm_complexity),
            "positive_heads": len(ranking),
            "metadata": {
                "code_commit": s20.code_commit(),
                "conditions": list(cicm_settings),
                "rows": len(cicm_rows),
                "elapsed_seconds": time.monotonic() - started,
                "processes": 1,
                "structure": structure,
            },
        }
        s20.write_private_json(
            args.out / "s29_cicm_metrics.json", cicm_report
        )
        print(json.dumps(cicm_report, indent=2), flush=True)
        return 0
    finally:
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--auto-spans", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "instaboost", "cicm"), default="all")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
