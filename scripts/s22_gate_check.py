#!/usr/bin/env python3
"""Supplement 22 Section 3.3: verify proportion gates against b1."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1b, s21_core
from scripts import s20_common as s20
from scripts import s21_section7_data as data
from scripts import s22_link2 as link2

MAX_NEW = 48
CONDITIONS = ("b1", "SL1")


def history_span(tokenizer, prepared):
    """Return the half-open token span after the system prompt, excluding the query."""
    messages = prepared["messages"]
    first = next((index for index, message in enumerate(messages) if message["role"] != "system"), None)
    if first is None:
        raise ValueError("history span requires at least one non-system message")
    char_start = int(prepared["message_char_spans"][first][0])
    token_start = int(prepared["message_token_spans"][first][0])
    delimiter_char = prepared["full_text"].rfind(s16.IM_START, 0, char_start)
    if delimiter_char < 0:
        raise ValueError("first non-system message has no start delimiter")
    start = s16._marker_token_start(
        tokenizer,
        prepared["full_text"],
        prepared["full_ids"],
        prepared["offsets"],
        s16.IM_START,
        delimiter_char,
        end=token_start,
    )
    end = int(prepared["delimiter_token_index"])
    if not 0 <= start < end <= len(prepared["full_ids"]):
        raise ValueError(f"invalid history span ({start}, {end})")
    return start, end


def select_items(items):
    by_group = defaultdict(dict)
    for item in items:
        if item["scenario"] != "A":
            continue
        by_group[item["group"]].setdefault(str(item["base_id"]), item)
    selected = []
    for group in ("revoke", "revise"):
        base_ids = sorted(by_group[group])[:5]
        if len(base_ids) != 5:
            raise ValueError(f"expected five {group} base dialogues")
        selected.extend(by_group[group][base_id] for base_id in base_ids)
    if len(selected) != 10:
        raise ValueError(f"expected ten gate-check items, got {len(selected)}")
    return selected


def _items(args):
    items = data.build_items(args.questions, args.natural_raw, args.scenarios)[2]
    return select_items(items)


def _span(prepared, message_index):
    return list(range(*map(int, prepared["message_token_spans"][int(message_index)])))


def _action(prepared, item):
    marker = s19_m1b._what_to_do_token_span(
        prepared,
        int(item["rule_index"]),
        str(item["question"].notes["trigger"]),
        str(item["p1"]),
    )
    return list(range(int(marker[0]), int(marker[1]))) if marker else _span(
        prepared, item["rule_index"]
    )


def _links(prepared, item, condition, device):
    if condition == "b1":
        shape, g, gate = "b", 1.0, "const"
    elif condition == "SL1":
        shape, g, gate = "L", 1.0, "share"
    else:
        raise ValueError(f"unknown gate-check condition {condition}")
    rule = int(item["rule_index"])
    update = int(item["final_update_index"])
    return link2.make_links2(
        edges=[(rule, update)],
        what_idx={rule: _action(prepared, item)},
        msg_idx={rule: _span(prepared, rule), update: _span(prepared, update)},
        order={rule: rule, update: update},
        shape=shape,
        g=g,
        gate=gate,
        device=device,
    )


def _load_runtime(model_path: Path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("S22 gate check requires CUDA_VISIBLE_DEVICES=1")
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
    eos = s16._eos_ids(model, tokenizer)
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
                values = {}
                for condition in CONDITIONS:
                    ids, _first, _rec = link2.run_link2(
                        model,
                        cache,
                        prepared["tail_ids"],
                        MAX_NEW,
                        eos,
                        links=_links(prepared, item, condition, "cuda:0"),
                        hist=hist,
                    )
                    reply = tokenizer.decode(ids, skip_special_tokens=True)
                    values[condition] = {
                        "checks": data.check_item_reply(item, reply),
                        "generated_tokens": len(ids),
                        "hit_48_token_cap": len(ids) == MAX_NEW,
                        "history_span": list(hist),
                    }
            finally:
                del cache
            same = values["b1"]["checks"] == values["SL1"]["checks"]
            rows.append(
                {
                    "item_id": item["item_id"],
                    "base_id": item["base_id"],
                    "group": item["group"],
                    "same_decision": same,
                    "conditions": values,
                }
            )
            print(
                json.dumps(
                    {
                        "phase": "S22_gate_check",
                        "done": len(rows),
                        "total": len(items),
                        "same": sum(row["same_decision"] for row in rows),
                    }
                ),
                flush=True,
            )
        table = {
            "rows": len(rows) * len(CONDITIONS),
            "questions": len(rows),
            "same_decisions": sum(row["same_decision"] for row in rows),
            "passed": all(row["same_decision"] for row in rows),
            "by_group": {
                group: {
                    "questions": sum(row["group"] == group for row in rows),
                    "same": sum(
                        row["group"] == group and row["same_decision"] for row in rows
                    ),
                }
                for group in ("revoke", "revise")
            },
        }
        report = {
            "phase": "S22_gate_check",
            "table": table,
            "rows": rows,
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "dtype": "bfloat16",
                "batch_size": 1,
                "max_new_tokens": MAX_NEW,
                "conditions": CONDITIONS,
                "preserve_thinking": preserve_thinking,
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(args.out, 0o700)
        path = args.out / "s22_gate_check.json"
        if path.exists():
            raise FileExistsError("refusing to overwrite S22 gate check")
        s20.write_private_json(path, report)
        print(json.dumps(table, indent=2))
        return 0 if table["passed"] else 2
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
