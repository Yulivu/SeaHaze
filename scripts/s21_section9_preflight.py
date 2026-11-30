#!/usr/bin/env python3
"""Supplement 21 Section 9 preflight for the Qwen3.8 comparison."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s20_common as s20
from scripts import s21_core
from scripts import s21_section7_data as data


def _load_runtime(model_path: Path):
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("Section 9 preflight must set CUDA_VISIBLE_DEVICES=1")
    name = s21_core.register_attention()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model, loading_info = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation=name,
        low_cpu_mem_usage=True,
        local_files_only=True,
        output_loading_info=True,
    )
    model.eval()
    model.to("cuda:0")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Section 9 preflight must see exactly one GPU")
    structure = s16.inspect_structure(model)
    structure["transformers_version"] = transformers.__version__
    structure["torch_version"] = torch.__version__
    return model, tokenizer, structure, loading_info


def _items(questions, natural_raw, scenarios):
    _, _, items = data.build_items(
        questions,
        natural_raw,
        scenarios,
    )
    selected = [
        item
        for item in items
        if item["scenario"] == "A" and item["trigger_variant"] == "original"
    ]
    selected.sort(key=lambda item: (item["group"], item["base_id"]))
    if len(selected) != 67:
        raise ValueError(f"expected 67 original natural items, got {len(selected)}")
    return selected[:5]


def _prepare(tokenizer, item):
    return s17._prepare_messages(
        tokenizer,
        item["messages"],
        target_index=None,
        preserve_thinking=False,
    )


def run(args) -> int:
    import torch

    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(args.out, 0o700)
    metrics_path = args.out / "s21_section9_preflight.json"
    if metrics_path.exists():
        raise FileExistsError("refusing to overwrite existing preflight metrics")
    items = _items(args.questions, args.natural_raw, args.scenarios)
    model, tokenizer, structure, loading_info = _load_runtime(args.model)
    eos = s16._eos_ids(model, tokenizer)
    template_pass = 0
    output_pass = 0
    attention_pass = 0
    output_rows = []
    try:
        for item in items:
            rendered = str(
                tokenizer.apply_chat_template(
                    item["messages"],
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=False,
                    preserve_thinking=False,
                )
            )
            template_pass += int("<think>" not in rendered)
            prepared = _prepare(tokenizer, item)
            diagnostic_ids = s16._greedy_with_bias(
                model,
                prepared["prefix_ids"],
                prepared["tail_ids"],
                None,
                max_new=16,
                eos_ids=(),
            )
            normal_ids = s16._greedy_with_bias(
                model,
                prepared["prefix_ids"],
                prepared["tail_ids"],
                None,
                max_new=16,
                eos_ids=eos,
            )
            cache = s21_core.read_prefix(model, prepared["prefix_ids"])
            explicit_ids, first_logits = s21_core.run_condition(
                model,
                cache,
                prepared["tail_ids"],
                None,
                [],
                16,
                eos,
                return_first=True,
            )
            del cache
            unique_ratio = (
                len(set(diagnostic_ids)) / len(diagnostic_ids)
                if diagnostic_ids
                else 0.0
            )
            finite = bool(torch.isfinite(first_logits).all().item())
            output_ok = len(diagnostic_ids) >= 10 and unique_ratio > 0.3 and finite
            attention_ok = normal_ids[:16] == explicit_ids[:16]
            output_pass += int(output_ok)
            attention_pass += int(attention_ok)
            output_rows.append(
                {
                    "item_id": item["item_id"],
                    "diagnostic_tokens": len(diagnostic_ids),
                    "normal_unique_ratio": unique_ratio,
                    "normal_tokens_with_eos": len(normal_ids),
                    "explicit_tokens": len(explicit_ids),
                    "explicit_first16_match": attention_ok,
                }
            )
        layers = structure["full_attention_layers_zero_based"]
        structure_ok = layers == list(range(3, 64, 4))
        missing = list(loading_info.get("missing_keys") or [])
        unexpected = list(loading_info.get("unexpected_keys") or [])
        allowed_extra = all(
            any(part in value.lower() for part in ("mtp", "vision", "visual"))
            for value in unexpected
        )
        report = {
            "phase": "Supplement21_Section9_Preflight",
            "checks": {
                "structure_pass": structure_ok,
                "template_pass": f"{template_pass}/5",
                "output_pass": f"{output_pass}/5",
                "attention_pass": f"{attention_pass}/5",
                "missing_keys": missing,
                "unexpected_keys": unexpected,
                "unexpected_only_mtp_or_visual": allowed_extra,
            },
            "rows": output_rows,
            "metadata": {
                "code_commit": s20.code_commit(),
                "model": str(args.model),
                "gpu": "GPU1",
                "structure": structure,
                "deviations": [
                    "Output-health length uses EOS-suppressed 16-token greedy; "
                    "normal EOS generation is retained for attention equivalence."
                ],
            },
        }
        report["pass"] = (
            structure_ok
            and template_pass == 5
            and output_pass == 5
            and attention_pass >= 5
            and allowed_extra
            and not any("language_model" in value.lower() for value in missing)
        )
        s20.write_private_json(metrics_path, report)
        print(
            {
                "pass": report["pass"],
                "template": report["checks"]["template_pass"],
                "output": report["checks"]["output_pass"],
                "attention": report["checks"]["attention_pass"],
            }
        )
        return 0 if report["pass"] else 1
    finally:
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
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
