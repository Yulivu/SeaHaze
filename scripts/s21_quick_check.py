#!/usr/bin/env python3
"""Supplement 21 addendum Section 2.2 quick GPU check."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s19_m1b, s21_core
from scripts import s20_common as s20
from scripts import s21_link_core as link
from scripts import s21_section7_data as data
from scripts import s21_section7_run as section7

MAX_NEW = 48


def _load_runtime(model_path: Path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("quick check must set CUDA_VISIBLE_DEVICES=1")
    name = link.register_link_attention()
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
    if torch.cuda.device_count() != 1:
        raise RuntimeError("quick check must see exactly one GPU")
    structure = s16.inspect_structure(model)
    structure["transformers_version"] = transformers.__version__
    structure["torch_version"] = torch.__version__
    return model, tokenizer, structure


def _items(args):
    items = data.build_items(args.questions, args.natural_raw, args.scenarios)[2]
    selected = []
    for group in ("revoke", "revise"):
        rows = [
            item
            for item in items
            if item["scenario"] == "A"
            and item["group"] == group
            and item["trigger_variant"] == "original"
        ]
        selected.extend(sorted(rows, key=lambda item: item["base_id"])[:10])
    if len(selected) != 20:
        raise ValueError(f"expected 20 quick-check items, got {len(selected)}")
    return selected


def _link(move, new, g):
    import torch

    return {
        "move": torch.tensor(sorted(move), dtype=torch.long, device="cuda:0"),
        "copy": torch.empty(0, dtype=torch.long, device="cuda:0"),
        "new": torch.tensor(sorted(new), dtype=torch.long, device="cuda:0"),
        "g": float(g),
    }


def _run(model, tokenizer, cache, tail, eos, *, bias=None, links=()):
    ids, _ = link.run_link(model, cache, tail, MAX_NEW, eos, bias=bias, links=links)
    return tokenizer.decode(ids, skip_special_tokens=True)


def run(args) -> int:
    import torch

    items = _items(args)
    reference = {
        (row["item_id"], row["condition"]): row
        for row in s20.read_jsonl(args.reference)
        if row["condition"] == "FWD-T"
    }
    model, tokenizer, structure = _load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    rows = []
    started = time.monotonic()
    try:
        for item in items:
            messages, meta = data.messages_for_condition(item, "none", {})
            prepared = s17._prepare_messages(tokenizer, messages, target_index=None)
            cache = s21_core.read_prefix(model, prepared["prefix_ids"])
            marker = s19_m1b._what_to_do_token_span(
                prepared,
                int(meta["rule_index"]),
                str(item["question"].notes["trigger"]),
                str(item["question"].notes["phrase_p1"]),
            )
            action = marker or prepared["message_token_spans"][int(meta["rule_index"])]
            m1 = section7._bias_condition(prepared, item, meta, "M1", None)
            m1r = section7._bias_condition(prepared, item, meta, "M1-r", marker)
            whole, what, new = link.idx_from_bias(
                m1[: len(prepared["full_ids"])],
                m1r[: len(prepared["full_ids"])],
            )
            m1b = s20.combine_attention_bias(
                len(prepared["full_ids"]) + MAX_NEW,
                update_spans=[],
                mask_spans=[action],
                k=16,
            )
            replies = {
                "M1": _run(model, tokenizer, cache, prepared["tail_ids"], eos, bias=m1),
                "T0": _run(
                    model,
                    tokenizer,
                    cache,
                    prepared["tail_ids"],
                    eos,
                    links=[_link(whole, new, 0.0)],
                ),
                "M1-b": _run(model, tokenizer, cache, prepared["tail_ids"], eos, bias=m1b),
                "b0": _run(
                    model,
                    tokenizer,
                    cache,
                    prepared["tail_ids"],
                    eos,
                    links=[_link(what, new, 0.0)],
                ),
                "T1": _run(
                    model,
                    tokenizer,
                    cache,
                    prepared["tail_ids"],
                    eos,
                    links=[_link(whole, new, 1.0)],
                ),
            }
            checks = {condition: data.check_item_reply(item, reply) for condition, reply in replies.items()}
            fwd_ref = reference.get((item["item_id"], "FWD-T"))
            rows.append(
                {
                    "item_id": item["item_id"],
                    "group": item["group"],
                    "T0_equals_M1": checks["T0"] == checks["M1"],
                    "b0_equals_M1b": checks["b0"] == checks["M1-b"],
                    "T1_equals_stored_FWD_T": (
                        bool(fwd_ref) and checks["T1"] == fwd_ref["checks"]
                    ),
                    "checks": checks,
                }
            )
        total_equivalence = sum(
            row["T0_equals_M1"] + row["b0_equals_M1b"] for row in rows
        )
        report = {
            "phase": "S21_addendum_quick_check",
            "rows": rows,
            "equivalence": {"k": total_equivalence, "n": 40},
            "T1_vs_stored_FWD_T": {
                "k": sum(row["T1_equals_stored_FWD_T"] for row in rows),
                "n": 20,
            },
            "pass": total_equivalence >= 38,
            "old_FWD_valid": sum(row["T1_equals_stored_FWD_T"] for row in rows) >= 18,
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "dtype": "bfloat16",
                "batch_size": 1,
                "max_new_tokens": MAX_NEW,
                "structure": structure,
                "elapsed_seconds": time.monotonic() - started,
            },
        }
        args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(args.out, 0o700)
        path = args.out / "s21_quick_check.json"
        if path.exists():
            raise FileExistsError("refusing to overwrite quick-check result")
        s20.write_private_json(path, report)
        print(
            json.dumps(
                {
                    "pass": report["pass"],
                    "equivalence": report["equivalence"],
                    "T1_vs_stored_FWD_T": report["T1_vs_stored_FWD_T"],
                    "old_FWD_valid": report["old_FWD_valid"],
                },
                indent=2,
            )
        )
        return 0 if report["pass"] else 1
    finally:
        link.LK.update(on=False, bias=None, links=[], pairs=[], n=0)
        s21_core.reset_execution_state()
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
