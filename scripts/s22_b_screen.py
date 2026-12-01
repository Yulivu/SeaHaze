#!/usr/bin/env python3
"""Supplement 22 Section 4: scenario B first-token KL screening."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1b, s21_core
from scripts import s20_common as s20
from scripts import s21_section7_data as data
from scripts import s21_section7_run as section7
from scripts import s22_link2 as link2
from scripts.s22_a_screen import VERSIONS, condition_spec
from scripts.s22_gate_check import history_span

CONDITIONS = ("none", "M1-r", "route", *VERSIONS)


def _items(args):
    items = data.build_items(args.questions, args.natural_raw, args.scenarios)[2]
    selected = [item for item in items if item["scenario"] == "B"]
    if len(selected) != 134:
        raise ValueError(f"expected 134 B items, got {len(selected)}")
    return selected


def _span(prepared, message_index):
    return list(range(*map(int, prepared["message_token_spans"][int(message_index)])))


def _marker(prepared, item):
    marker = s19_m1b._what_to_do_token_span(
        prepared,
        int(item["rule_index"]),
        str(item["question"].notes["trigger"]),
        str(item["p1"]),
    )
    return marker or prepared["message_token_spans"][int(item["rule_index"])]


def _links(prepared, item, condition):
    spec = condition_spec(condition)
    rule = int(item["rule_index"])
    update = int(item["final_update_index"])
    marker = _marker(prepared, item)
    return link2.make_links2(
        edges=[(rule, update)],
        what_idx={rule: list(range(int(marker[0]), int(marker[1])))},
        msg_idx={rule: _span(prepared, rule), update: _span(prepared, update)},
        order={rule: rule, update: update},
        shape=spec["shape"],
        g=spec["g"],
        gate=spec["gate"],
        device="cuda:0",
    )


def _forward(model, prepared, item, condition, cache, hist):
    bias = None
    pairs = []
    links = []
    if condition == "M1-r":
        bias = section7._bias_condition(prepared, item, item, "M1-r", _marker(prepared, item))
    elif condition == "route":
        marker = _marker(prepared, item)
        pairs = [
            (
                _span(prepared, int(item["final_update_index"])),
                list(range(int(marker[0]), int(marker[1]))),
            )
        ]
    elif condition in VERSIONS:
        links = _links(prepared, item, condition)
    _ids, first, record = link2.run_link2(
        model,
        cache,
        prepared["tail_ids"],
        0,
        (),
        bias=bias,
        links=links,
        pairs=pairs,
        hist=hist,
        record=condition == "SL16",
    )
    return first, record


def _kl(base, other):
    import torch

    base_logp = torch.log_softmax(base.float(), -1)
    other_logp = torch.log_softmax(other.float(), -1)
    return float(torch.sum(base_logp.exp() * (base_logp - other_logp)).item())


def _load_runtime(model_path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S22 scenario B requires CUDA_VISIBLE_DEVICES=1")
    name = link2.register_link2_attention()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation=name,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()
    model.to("cuda:0")
    structure = s16.inspect_structure(model)
    structure["transformers_version"] = transformers.__version__
    structure["torch_version"] = torch.__version__
    return model, tokenizer, structure


def run(args) -> int:
    import torch

    items = _items(args)
    model, tokenizer, structure = _load_runtime(args.model)
    preserve_thinking = False if args.qwen38 else None
    started = time.monotonic()
    rows = []
    try:
        for item in items:
            prepared = s17._prepare_messages(
                tokenizer,
                item["messages"],
                target_index=None,
                preserve_thinking=preserve_thinking,
            )
            hist = history_span(tokenizer, prepared)
            cache = s21_core.read_prefix(model, prepared["prefix_ids"])
            try:
                base, _record = _forward(model, prepared, item, "none", cache, hist)
                row = {
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": item["group"],
                }
                for condition in CONDITIONS[1:]:
                    other, record = _forward(
                        model, prepared, item, condition, cache, hist
                    )
                    row[condition] = _kl(base, other)
                    if condition == "SL16":
                        row["share_top10"] = link2.top_share(record, 0)
                rows.append(row)
            finally:
                del cache
            if len(rows) % 10 == 0:
                print(
                    json.dumps(
                        {
                            "phase": "S22_B_screen",
                            "done": len(rows),
                            "total": len(items),
                        }
                    ),
                    flush=True,
                )

        kl = {}
        for condition in CONDITIONS[1:]:
            values = sorted(float(row[condition]) for row in rows)
            kl[condition] = {
                "median": statistics.median(values),
                "p90": values[max(0, math.ceil(0.9 * len(values)) - 1)],
            }
        shares = sorted(float(row["share_top10"]) for row in rows)
        report = {
            "phase": "S22_B_screen",
            "rows": rows,
            "kl": kl,
            "share_top10": {
                "n": len(shares),
                "median": statistics.median(shares),
                "p90": shares[max(0, math.ceil(0.9 * len(shares)) - 1)],
            },
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "forward_only": True,
                "max_new_tokens": 0,
                "attention_path": "sdpa_link2",
                "conditions": CONDITIONS,
                "preserve_thinking": preserve_thinking,
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(args.out, 0o700)
        path = args.out / "s22_b_metrics.json"
        if path.exists():
            raise FileExistsError("refusing to overwrite scenario B metrics")
        s20.write_private_json(path, report)
        print(json.dumps({"kl": kl, "share_top10": report["share_top10"]}, indent=2))
    finally:
        link2.LK.update(
            on=False,
            bias=None,
            links=[],
            pairs=[],
            hist=None,
            rec=None,
            n=0,
        )
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qwen38", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
