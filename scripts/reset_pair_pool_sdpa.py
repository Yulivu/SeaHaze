#!/usr/bin/env python3
"""SDPA re-score of the 293-item position candidate pool.

The original pool used vLLM choice logprobs (FlashInfer/Triton). This runner
scores the same A/B/C/D pairs with an explicit Hugging Face SDPA forward pass
and writes independent checkpoints; it never edits the historical pool.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path

from scripts.reset_active_rejudge import private_create


def packed(pairs, tokenizer, pad):
    rows = []
    for pair in pairs:
        try:
            ids = tokenizer.apply_chat_template(
                pair["messages"], tokenize=True, add_generation_prompt=True,
                enable_thinking=False)
        except TypeError:
            ids = tokenizer.apply_chat_template(
                pair["messages"], tokenize=True, add_generation_prompt=True)
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        rows.append(list(ids))
    width = max(len(x) for x in rows)
    input_ids = [[pad] * (width - len(x)) + x for x in rows]
    mask = [[0] * (width - len(x)) + [1] * len(x) for x in rows]
    return input_ids, mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu):
        raise RuntimeError("unauthorized scoring process")

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    raw = (args.pool / "jobs_private.json").read_bytes()
    manifest = json.loads((args.pool / "manifest_private.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != manifest["jobs_digest"]:
        raise ValueError("pool digest mismatch")
    jobs = json.loads(raw)["items"]
    args.out.mkdir(mode=0o700, exist_ok=True)
    directory = args.out / f"gpu{args.gpu}"
    directory.mkdir(mode=0o700, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = set()
        for path in directory.glob("*.json"):
            match = re.fullmatch(r"(\d{6})\.(\d{4})\.json", path.name)
            if match is None:
                raise ValueError("invalid checkpoint name")
            row = json.loads(path.read_bytes())
            index = int(match.group(1))
            if (index in done or index >= len(jobs) or index % 2 != int(args.gpu)
                    or row.get("item_id") != jobs[index]["item_id"]
                    or row.get("jobs_digest") != manifest["jobs_digest"]
                    or row.get("model_revision") != args.model.name):
                raise ValueError("checkpoint mismatch")
            done.add(index)
        pending = [i for i in range(len(jobs)) if i % 2 == int(args.gpu) and i not in done]
        if not pending:
            print(json.dumps({"gpu": args.gpu, "complete": len(done)}), flush=True)
            return
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        encoded = [tokenizer.encode(c, add_special_tokens=False) for c in "ABCD"]
        if any(len(x) != 1 for x in encoded) or len({x[0] for x in encoded}) != 4:
            raise ValueError("choice letters are not distinct single tokens")
        choice_ids = [x[0] for x in encoded]
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        model = AutoModelForImageTextToText.from_pretrained(
            str(args.model), torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            low_cpu_mem_usage=True, local_files_only=True).eval()
        model.to("cuda:0")
        for index in pending:
            item = jobs[index]
            results = []
            for start in range(0, len(item["pairs"]), args.batch):
                group = item["pairs"][start:start + args.batch]
                input_ids, mask = packed(group, tokenizer, pad)
                tensor = torch.tensor(input_ids, device="cuda:0")
                attention = torch.tensor(mask, device="cuda:0")
                with torch.no_grad():
                    logits = model(input_ids=tensor, attention_mask=attention).logits[:, -1]
                values = logits[:, choice_ids].float()
                probs = torch.softmax(values, dim=-1).cpu().tolist()
                for pair, prob in zip(group, probs, strict=True):
                    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in prob):
                        raise ValueError("nonfinite choice probability")
                    results.append({"old_index": pair["old_index"],
                                    "update_index": pair["update_index"],
                                    "probabilities": prob,
                                    "change_probability": prob[0] + prob[1]})
            row = {"item_id": item["item_id"], "jobs_digest": manifest["jobs_digest"],
                   "model_revision": args.model.name, "attention_backend": "sdpa",
                   "pairs": results}
            for attempt in range(10000):
                try:
                    private_create(directory / f"{index:06d}.{attempt:04d}.json", row)
                    break
                except FileExistsError:
                    continue
            else:
                raise RuntimeError("checkpoint attempts exhausted")
            print(json.dumps({"gpu": args.gpu, "completed_item": index,
                              "pairs": len(item["pairs"])}), flush=True)


if __name__ == "__main__":
    main()
