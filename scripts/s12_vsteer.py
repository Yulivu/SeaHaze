#!/usr/bin/env python3
"""S12 V-Steer adaptation with given positions and cached-value steering."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s22_f_run, s31_version

GAMMA_A = 2.5
GAMMA_B = 0.75


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _span_mask(total: int, start: int, end: int) -> torch.Tensor:
    mask = torch.zeros(total, dtype=torch.bool)
    mask[int(start) : int(end)] = True
    return mask


def _value_mask(
    prepared: dict,
    item: dict,
    *,
    span_mode: str = "value",
) -> tuple[torch.Tensor, str]:
    target = int(item["positions"]["setting_message_index"])
    message_start, message_end = prepared["message_token_spans"][target]
    if span_mode == "whole_rule":
        return _span_mask(len(prepared["full_ids"]), message_start, message_end), "whole_rule_span"
    if span_mode != "value":
        raise ValueError(f"unknown B span mode: {span_mode}")
    message_char_start, _message_char_end = prepared["message_char_spans"][target]
    content = str(prepared["messages"][target]["content"]).strip()
    value = str(item["setting"].get("old_value") or "")
    positions = []
    cursor = 0
    while value and (found := content.find(value, cursor)) >= 0:
        positions.append(found)
        cursor = found + len(value)
    if len(positions) == 1:
        start = message_char_start + positions[0]
        end = start + len(value)
        token_start, token_end = s16._token_span_for_char_range(
            prepared["offsets"],
            start,
            end,
        )
        if message_start <= token_start < token_end <= message_end:
            return _span_mask(len(prepared["full_ids"]), token_start, token_end), "old_value_span"
    return _span_mask(len(prepared["full_ids"]), message_start, message_end), "whole_setting_fallback"


def _selected_heads(
    stats: list[dict],
    *,
    n_q: int | None = None,
    n_kv: int | None = None,
) -> dict[int, list[int]]:
    if (n_q is None) != (n_kv is None):
        raise ValueError("n_q and n_kv must be provided together")
    if n_q is not None and n_kv is not None and n_q % n_kv:
        raise ValueError("query-head count is not divisible by KV-head count")
    output = {}
    for row in stats:
        if float(row["mean_delta"]) > 0:
            head = int(row["head"])
            if n_q is not None and n_kv is not None:
                head //= n_q // n_kv
            output.setdefault(int(row["layer"]), []).append(head)
    for layer, heads in output.items():
        output[layer] = sorted(set(heads))
    return output


def _decoder_layers(model):
    current = model.model
    for _ in range(4):
        if hasattr(current, "layers"):
            return current.layers
        if hasattr(current, "language_model"):
            current = current.language_model
            continue
        if hasattr(current, "model"):
            current = current.model
            continue
        break
    raise AttributeError("could not locate decoder layers on the loaded model")


def _lm_head(model):
    frontier = [(model, 0)]
    visited = set()
    while frontier:
        candidate, depth = frontier.pop(0)
        if candidate is None or id(candidate) in visited or depth > 5:
            continue
        visited.add(id(candidate))
        head = getattr(candidate, "lm_head", None)
        if head is not None and hasattr(head, "weight"):
            return head
        for name in ("language_model", "model"):
            child = getattr(candidate, name, None)
            if child is not None:
                frontier.append((child, depth + 1))
    embedding = getattr(getattr(model, "language_model", None), "embed_tokens", None)
    if embedding is None:
        embedding = getattr(getattr(model, "model", None), "embed_tokens", None)
    if embedding is not None and hasattr(embedding, "weight"):
        return embedding
    raise AttributeError("could not locate the output language-model head")


def _head_stats(model, structure, attention, values, r_dir, a_mask, b_mask):
    n_q = int(structure["num_attention_heads"])
    first_values = next(iter(values.values()))
    n_kv = first_values.shape[1]
    if n_q % n_kv:
        raise ValueError("query-head count is not divisible by KV-head count")
    head_to_kv = torch.arange(n_q, device=first_values.device) // (n_q // n_kv)
    d_head = first_values.shape[-1]
    q_a = {}
    q_b = {}
    layers = _decoder_layers(model)
    for layer, attn in attention.items():
        layer_values = values[layer][0].float()
        weight = layers[int(layer)].self_attn.o_proj.weight.float()
        head_direction = (r_dir @ weight).view(n_q, d_head)
        values_q = layer_values[head_to_kv]
        contribution = attn.float() * torch.einsum(
            "hkd,hd->hk",
            values_q,
            head_direction,
        )
        q_a[int(layer)] = contribution[:, a_mask].sum(-1)
        q_b[int(layer)] = contribution[:, b_mask].sum(-1)
    return q_a, q_b


def _discover_heads(model, tokenizer, structure, items, out: Path, span_mode: str):
    path = out / "head_selection.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    sums = {}
    counts = Counter()
    for index, item in enumerate(items, start=1):
        prepared = s17._prepare_messages(
            tokenizer,
            item["messages"],
            target_index=None,
            preserve_thinking=False,
        )
        update = int(item["positions"]["update_message_index"])
        update_start, update_end = prepared["message_token_spans"][update]
        a_mask = _span_mask(len(prepared["full_ids"]), update_start, update_end)
        b_mask, _source = _value_mask(prepared, item, span_mode=span_mode)
        s16._reset_ctx()
        s16.CTX.update(
            vsteer_capture=True,
            vsteer_attention_store={},
            vsteer_value_store={},
        )
        try:
            with torch.inference_mode():
                output = model(
                    input_ids=s16._ids_tensor(prepared["full_ids"]),
                    use_cache=False,
                    logits_to_keep=1,
                )
            pred = int(output.logits[0, -1].argmax().item())
            r_dir = _lm_head(model).weight[pred].float()
            with torch.inference_mode():
                q_a, q_b = _head_stats(
                    model,
                    structure,
                    s16.CTX["vsteer_attention_store"],
                    s16.CTX["vsteer_value_store"],
                    r_dir,
                    a_mask,
                    b_mask,
                )
        finally:
            s16._reset_ctx()
            torch.cuda.empty_cache()
        for layer in q_a:
            delta = (q_b[layer] - q_a[layer]).float().cpu()
            sums.setdefault(layer, torch.zeros_like(delta))
            sums[layer] += delta
            counts[layer] += 1
        if index % 10 == 0 or index == len(items):
            print(
                json.dumps({"phase": "s12_head_discovery", "done": index, "total": len(items)}),
                flush=True,
            )
    stats = []
    for layer, values in sorted(sums.items()):
        means = (values / counts[layer]).tolist()
        for head, value in enumerate(means):
            stats.append({"layer": layer, "head": head, "mean_delta": float(value)})
    report = {
        "items": len(items),
        "selected_positive_mean_heads": sum(row["mean_delta"] > 0 for row in stats),
        "total_full_layer_heads": len(stats),
        "stats_private": stats,
    }
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return report


def _vsteer_generate(
    model,
    tokenizer,
    prepared,
    selected: dict[int, list[int]],
    a_mask,
    b_mask,
    eos,
    max_new,
):
    s16._reset_ctx()
    s16.CTX.update(
        vsteer_heads=selected,
        vsteer_a_mask=a_mask,
        vsteer_b_mask=b_mask,
        vsteer_gamma_a=GAMMA_A,
        vsteer_gamma_b=GAMMA_B,
        vsteer_capture=True,
        vsteer_attention_store={},
        vsteer_value_store={},
    )
    ids = []
    try:
        with torch.inference_mode():
            output = model(
                input_ids=s16._ids_tensor(prepared["full_ids"]),
                use_cache=True,
            )
            cache = output.past_key_values
            for layer, scaled_value in s16.CTX["vsteer_value_store"].items():
                cache.layers[int(layer)].values = scaled_value
            for step in range(max_new):
                token = int(output.logits[0, -1].argmax().item())
                s16._reset_ctx()
                if token in eos:
                    break
                ids.append(token)
                if step + 1 >= max_new:
                    break
                output = model(
                    input_ids=torch.tensor([[token]], dtype=torch.long, device="cuda:0"),
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = output.past_key_values
    finally:
        s16._reset_ctx()
    return ids, tokenizer.decode(ids, skip_special_tokens=True)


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


def run(args) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S12 requires CUDA_VISIBLE_DEVICES=1")
    discovery = [
        item
        for item in _read_jsonl(args.discovery_items)
        if item.get("operation") in {"revoke", "revise"}
    ]
    items = _read_jsonl(args.items)
    model, tokenizer, structure = s22_f_run._load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    selection = _discover_heads(
        model,
        tokenizer,
        structure,
        discovery,
        args.out,
        args.b_span_mode,
    )
    selected = _selected_heads(
        selection["stats_private"],
        n_q=int(structure["num_attention_heads"]),
        n_kv=int(structure["num_key_value_heads"]),
    )
    if not selected:
        raise RuntimeError("V-Steer discovered no positive-mean heads")
    rows_dir = args.out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    fallback = Counter()
    started = time.monotonic()
    try:
        for item_index, item in enumerate(items):
            base = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=False,
            )
            cache = s22_f_run.s21_core.read_prefix(model, base["prefix_ids"])
            try:
                none_path = rows_dir / f"{item_index:03d}_none.json"
                if none_path.exists():
                    none_row = json.loads(none_path.read_text(encoding="utf-8"))
                else:
                    ids, reply = _run_link(model, tokenizer, base, cache, eos, [], args.max_new_tokens)
                    none_row = {
                        "item_id": item["item_id"],
                        "base_id": item.get("base_id"),
                        "condition": "none",
                        "output_token_ids_private": ids,
                        "reply_private": reply,
                    }
                    _write(none_path, none_row)
                for condition in ("v4-given", "v-steer-given"):
                    path = rows_dir / f"{item_index:03d}_{condition}.json"
                    if path.exists():
                        continue
                    if (
                        item["operation"] not in {"revoke", "revise"}
                        or item.get("positions", {}).get("setting_message_index") is None
                        or item.get("positions", {}).get("update_message_index") is None
                    ):
                        _write(
                            path,
                            {
                                **none_row,
                                "condition": condition,
                                "copied_from": "none_not_applicable",
                            },
                        )
                        continue
                    target = int(item["positions"]["setting_message_index"])
                    update = int(item["positions"]["update_message_index"])
                    if condition == "v4-given":
                        links = [
                            {
                                "old": s31_version._indices(
                                    range(*base["message_token_spans"][target])
                                ),
                                "new": s31_version._indices(
                                    range(*base["message_token_spans"][update])
                                ),
                                "r": math.exp(4),
                            }
                        ]
                        mask = s31_version.user_mask_for_prepared(base, device="cuda:0")
                        ids, reply = s31_version.generate_with_version(
                            model,
                            tokenizer,
                            cache,
                            base,
                            links,
                            g=16,
                            max_new=args.max_new_tokens,
                            eos=eos,
                            user_mask=mask,
                            record_user_mask=mask,
                        )
                    else:
                        a_mask = _span_mask(
                            len(base["full_ids"]),
                            *base["message_token_spans"][update],
                        )
                        b_mask, source = _value_mask(
                            base,
                            item,
                            span_mode=args.b_span_mode,
                        )
                        fallback[source] += 1
                        ids, reply = _vsteer_generate(
                            model,
                            tokenizer,
                            base,
                            selected,
                            a_mask,
                            b_mask,
                            eos,
                            args.max_new_tokens,
                        )
                    _write(
                        path,
                        {
                            "item_id": item["item_id"],
                            "base_id": item.get("base_id"),
                            "condition": condition,
                            "output_token_ids_private": ids,
                            "reply_private": reply,
                        },
                    )
            finally:
                del cache, base
                torch.cuda.empty_cache()
            if (item_index + 1) % 10 == 0 or item_index + 1 == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "s12_vsteer",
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
    with (args.out / "vsteer_rows_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "items": len(items),
        "rows": len(rows),
        "conditions": ["none", "v4-given", "v-steer-given"],
        "selected_heads": selection["selected_positive_mean_heads"],
        "total_heads": selection["total_full_layer_heads"],
        "gamma_a": GAMMA_A,
        "gamma_b": GAMMA_B,
        "old_value_span_sources": dict(fallback),
        "structure": structure,
        "elapsed_seconds": time.monotonic() - started,
    }
    (args.out / "vsteer_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--discovery-items", type=Path, required=True)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--b-span-mode", choices=("value", "whole_rule"), default="value")
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
