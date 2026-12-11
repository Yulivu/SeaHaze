#!/usr/bin/env python3
"""P13 section-one changed-item generation; gates and controls remain separate."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
from pathlib import Path

from scripts.reset_p7_eight_main import memory_fraction, select_items, valid_output
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from scripts.reset_p13_backend import CONDITIONS, MAX_NEW, Backend, replay_messages
from scripts.reset_p13_positions import given_spec
from seahaze.reset.input_guard import require_resolved_histories


def changed_items(items, *, expected_total=395, expected_changed=146):
    selected = select_items(items, expected_total)
    changed = [item for item in selected if item["operation"] in {"revoke", "revise"}]
    if len(changed) != expected_changed:
        raise ValueError("unexpected P13 changed-item count")
    return changed


def preflight(items, tokenizer, prepare):
    from scripts import s16_attention as s16

    for item in items:
        base = prepare(tokenizer, item["messages"], target_index=None, preserve_thinking=False)
        for variant in ("SA-1", "SA-2", "SA-3"):
            given_spec(item, base, variant)
        for both in (False, True):
            replay = prepare(tokenizer, replay_messages(item, both), target_index=None, preserve_thinking=False)
            if len(replay["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
                raise ValueError("P13 replay prompt exceeds context")
        if len(base["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
            raise ValueError("P13 prompt exceeds context")
    return len(items)


def checkpoints(directory, items, run_id, commit):
    rows = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{2})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected P13 checkpoint filename")
        index, number = map(int, match.groups()[:2])
        if index >= len(items) or number >= len(CONDITIONS):
            raise ValueError("P13 checkpoint index out of range")
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        condition = CONDITIONS[number]
        if (row.get("item_id") != items[index]["item_id"] or row.get("condition") != condition
                or row.get("run_id") != run_id or row.get("code_commit") != commit
                or row.get("backend") != "huggingface"):
            raise ValueError("P13 checkpoint provenance mismatch")
        valid_output(row.get("output_token_ids_private"), row.get("reply_private"))
        key = index, condition
        if key in rows:
            raise ValueError("duplicate P13 checkpoint")
        rows[key] = row
    incomplete = False
    for index in range(len(items)):
        flags = [(index, condition) in rows for condition in CONDITIONS]
        if (incomplete and any(flags)) or flags != sorted(flags, reverse=True):
            raise ValueError("P13 checkpoints are not a condition-complete prefix")
        incomplete |= not all(flags)
    return rows


def evaluate(items, backend, directory, *, run_id, commit, check_gpu):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = checkpoints(directory, items, run_id, commit)
    for index, item in enumerate(items):
        if all((index, condition) in rows for condition in CONDITIONS):
            continue
        check_gpu()
        try:
            backend.prepare(item)
            for number, condition in enumerate(CONDITIONS):
                if (index, condition) in rows:
                    continue
                check_gpu()
                ids, reply = backend.generate(condition)
                valid_output(ids, reply)
                check_gpu()
                row = {"run_id": run_id, "code_commit": commit, "backend": "huggingface",
                       "item_id": item["item_id"], "base_id": item["base_id"], "condition": condition,
                       "output_token_ids_private": ids, "reply_private": reply}
                for attempt in range(10_000):
                    try:
                        _private_create(directory / f"{index:06d}.{number:02d}.{attempt:04d}.json", row)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise RuntimeError("P13 checkpoint attempts exhausted")
                rows[(index, condition)] = row
            print(json.dumps({"phase": "p13_changed", "complete_prefix": index + 1, "items": len(items)}), flush=True)
        finally:
            backend.finish_item()
    if len(checkpoints(directory, items, run_id, commit)) != len(items) * len(CONDITIONS):
        raise ValueError("P13 changed generation incomplete")


def smoke(backend, check_gpu):
    from scripts import reset_p13_decode

    item = {"item_id": "synthetic-smoke", "reset_type": "T2", "operation": "revise",
            "setting": {"old_value": "friend"},
            "positions": {"setting_message_index": 1, "update_message_index": 3},
            "messages": [{"role": "system", "content": "You are a helpful assistant. " * 80},
                         {"role": "user", "content": 'When I greet you, call me "friend".'},
                         {"role": "assistant", "content": "Understood."},
                         {"role": "user", "content": 'Call me "guest" instead.'},
                         {"role": "assistant", "content": "Okay."}, {"role": "user", "content": "Hello!"}]}
    try:
        check_gpu()
        backend.prepare(item)
        baseline = backend.generate("none")
        empty = given_spec(item, backend.base, "SA-1")
        empty["links"] = []
        no_links = reset_p13_decode.generate(backend.model, backend.tokenizer, backend.base, backend.cache,
                                               backend.eos, spec=empty)
        zero = given_spec(item, backend.base, "SA-1")
        zero["links"][0]["p"] = 0
        no_weight = reset_p13_decode.generate(backend.model, backend.tokenizer, backend.base, backend.cache,
                                                backend.eos, spec=zero)
        if baseline != no_links or baseline != no_weight:
            raise ValueError("P13 no-link or zero-weight generation differs from none")
        for condition in CONDITIONS:
            check_gpu()
            ids, reply = backend.generate(condition)
            valid_output(ids, reply)
            if not ids or not reply.strip():
                raise ValueError("P13 synthetic GPU generation is empty")
            check_gpu()
    finally:
        backend.finish_item()


def run(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("P13 local model execution not authorized")
    if args.physical_gpu not in {"0", "1"} or os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError("P13 changed generation requires its selected physical GPU")
    if args.model.name != args.model_revision:
        raise ValueError("P13 model revision mismatch")
    raw = args.items.read_bytes()
    items = changed_items([json.loads(line) for line in raw.splitlines() if line.strip()],
                          expected_total=args.expected_total, expected_changed=args.expected_changed)
    require_resolved_histories(items)
    random.Random(args.seed).shuffle(items)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = {"stage": "p13_section1_changed_generation", "run_id": args.run_id, "code_commit": args.code_commit,
                "backend": "huggingface", "items_digest_private": hashlib.sha256(raw).hexdigest(),
                "items": len(items), "conditions": list(CONDITIONS), "seed": args.seed,
                "max_new_tokens": MAX_NEW, "model_revision": args.model_revision, "physical_gpu": args.physical_gpu,
                "thinking": False, "temperature": 0, "batch_items": 1,
                "relevance_judges_complete": False, "wrong_position_control_complete": False, "g1_evaluated": False}
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P13 run already has a worker") from None
        path = args.out / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("P13 run manifest mismatch")
        else:
            _private_create(path, manifest)
        from transformers import AutoTokenizer

        from scripts import s17_target_interventions

        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        count = preflight(items, tokenizer, s17_target_interventions._prepare_messages)
        del tokenizer
        print(json.dumps({"phase": "p13_positions_preflight", "items": count}), flush=True)
        import torch

        def check_gpu():
            ensure_gpu_headroom(args.physical_gpu)

        check_gpu()
        torch.cuda.set_per_process_memory_fraction(memory_fraction(args.physical_gpu), 0)
        backend = Backend(args.model)
        try:
            check_gpu()
            smoke(backend, check_gpu)
            print(json.dumps({"phase": "p13_gpu_smoke_passed", "conditions": len(CONDITIONS)}), flush=True)
            evaluate(items, backend, args.out / "rows_private", run_id=args.run_id,
                     commit=args.code_commit, check_gpu=check_gpu)
        finally:
            backend.close()


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("run-id", "code-commit", "model-revision"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--expected-total", type=int, default=395)
    parser.add_argument("--expected-changed", type=int, default=146)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    main()
