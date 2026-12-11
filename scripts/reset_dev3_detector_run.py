#!/usr/bin/env python3
"""HF-forward-only chronological detector on one checked dev3 history shard."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from scripts.reset_fresh_generate_stage import MemoryGuard, private_write
from scripts.reset_p7_eight_main import memory_fraction
from scripts.reset_p11_a_dev import ensure_gpu_headroom
from scripts.reset_p13_detector_engine import prepare_histories, run_histories
from scripts.reset_p13_hf_logits import HFNextLogits


def score_focus(items, mapping, histories, states):
    by_id = {history["history_id"]: state for history, state in zip(histories, states, strict=True)}
    counts = defaultdict(Counter)
    for item in items:
        state = by_id.get(mapping[item["item_id"]])
        if state is None or item["operation"] not in {"revoke", "revise", "mention"}:
            continue
        update = item["positions"]["update_message_index"]
        setting = item["positions"]["setting_message_index"]
        links = [link for link in state.links if link["update_message_index"] == update]
        for group in ("all", f"R={item['r_count']}", f"ambiguity={item['ambiguity']}"):
            row = counts[group]
            if item["operation"] == "mention":
                row["mention_total"] += 1
                row["mention_false_links"] += bool(links)
            else:
                row["changed_total"] += 1
                row["changed_correct_link"] += any(link["setting_message_index"] == setting for link in links)
                row["changed_wrong_link"] += any(link["setting_message_index"] != setting for link in links)
    return {key: dict(value) for key, value in counts.items()}


def run(args):
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu) or os.getpid() != os.getpgrp()
            or os.getpid() != os.getsid(0) or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"):
        raise RuntimeError("detector needs its own authorized GPU session")
    os.umask(0o077)
    raw = args.items.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    all_histories, mapping = prepare_histories(items)
    histories = all_histories[args.gpu::2]
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = {"stage": "dev3_hf_detector", "code_commit": args.code_commit, "gpu": args.gpu,
                "items_digest_private": hashlib.sha256(raw).hexdigest(), "model_revision": args.model.name,
                "histories": len(histories), "backend": "hf_forward_only", "shards": 2}
    path = args.out / "manifest_private.json"
    if path.exists():
        if json.loads(path.read_bytes()) != manifest:
            raise ValueError("detector resume provenance mismatch")
    else:
        private_write(path, manifest)
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    guard = MemoryGuard(str(args.gpu))
    ensure_gpu_headroom(str(args.gpu))
    torch.cuda.set_per_process_memory_fraction(memory_fraction(str(args.gpu)), 0)
    guard.thread.start()
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            str(args.model), torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            low_cpu_mem_usage=True, local_files_only=True,
        ).to("cuda:0").eval()
        reader = HFNextLogits(model, torch)
        states = run_histories(histories, tokenizer, reader, args.out / "rows_private", run_id="dev3-detector",
                               code_commit=args.code_commit, model_revision=args.model.name, batch_size=1,
                               check_gpu=lambda: ensure_gpu_headroom(str(args.gpu)))
        result = {**manifest, "status": "complete", "focus_counts": score_focus(items, mapping, histories, states),
                  "false_link_scope": "annotated_focus_update_only; other user turns unknown"}
        summary = args.out / "summary_private.json"
        if summary.exists():
            if json.loads(summary.read_bytes()) != result:
                raise ValueError("detector completed summary differs")
        else:
            private_write(summary, result)
    finally:
        guard.stop.set()


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", type=int, choices=(0, 1), required=True)
    parser.add_argument("--code-commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
