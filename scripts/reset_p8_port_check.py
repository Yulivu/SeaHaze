#!/usr/bin/env python3
"""P8 cross-family port check for unchanged-output token equality."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from scripts import s16_attention as s16
from scripts import s17_target_interventions as s17
from scripts import s22_f_run, s31_version
from scripts.reset_p4_main import _run_link


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("refusing model execution without --execute")
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1 to permit local model execution")
    items = _read_jsonl(args.items)
    item = next(
        value
        for value in items
        if value["operation"] in {"revoke", "revise"}
    )
    model, tokenizer, structure = s16._load_runtime(str(args.model))
    eos = s16._eos_ids(model, tokenizer)
    prepared = s17._prepare_messages(
        tokenizer,
        item["messages"],
        target_index=None,
        preserve_thinking=False,
    )
    cache = s22_f_run.s21_core.read_prefix(model, prepared["prefix_ids"])
    try:
        baseline_ids, baseline_reply = _run_link(
            model,
            tokenizer,
            prepared,
            cache,
            eos,
            [],
            args.max_new_tokens,
        )
        identity_ids, identity_reply = s31_version.generate_with_version(
            model,
            tokenizer,
            cache,
            prepared,
            [],
            g=1.0,
            max_new=args.max_new_tokens,
            eos=eos,
            user_mask=None,
        )
    finally:
        del cache, prepared
        s16._reset_ctx()
        del model
        torch.cuda.empty_cache()
    report = {
        "model": str(args.model),
        "item_id": item["item_id"],
        "baseline_tokens": len(baseline_ids),
        "identity_tokens": len(identity_ids),
        "token_ids_equal": baseline_ids == identity_ids,
        "text_equal": baseline_reply == identity_reply,
        "structure": structure,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_keys = (
        "baseline_tokens",
        "identity_tokens",
        "token_ids_equal",
        "text_equal",
    )
    print(json.dumps({key: report[key] for key in summary_keys}, indent=2))
    return 0 if report["token_ids_equal"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
