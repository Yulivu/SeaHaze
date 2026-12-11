#!/usr/bin/env python3
"""Run the eight-condition P7 protocol with private resumable checkpoints."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import subprocess
from pathlib import Path

from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom, validate_items
from seahaze.reset.design import p7_design_valid
from seahaze.reset.input_guard import require_resolved_histories
from seahaze.reset.revision_values import revision_value_status

CONDITIONS = ("none", "latest", "v4-given", "v-steer-given-action", "VS-inf-given",
              "CICM-extended-given", "CICM-original-given", "InstABoost-given")
MAX_NEW = 256


def select_items(items, expected):
    validate_items(items)
    selected = [item for item in items if p7_design_valid(item)
                and revision_value_status(item) in {"not_applicable", "different"}]
    if len(selected) != expected:
        raise ValueError("unexpected filtered item count")
    return selected


def load_rows(directory, items, run_id, code_commit):
    rows = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{2})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected checkpoint filename")
        index, condition_index = map(int, match.groups()[:2])
        if index >= len(items) or condition_index >= len(CONDITIONS):
            raise ValueError("checkpoint index outside run")
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        condition = CONDITIONS[condition_index]
        if (row.get("item_id") != items[index]["item_id"] or row.get("condition") != condition
                or row.get("run_id") != run_id or row.get("code_commit") != code_commit
                or row.get("backend") != "huggingface" or row.get("design_valid") != 1):
            raise ValueError("checkpoint provenance mismatch")
        valid_output(row.get("output_token_ids_private"), row.get("reply_private"))
        key = (index, condition)
        if key in rows:
            raise ValueError("duplicate complete checkpoint")
        rows[key] = row
    incomplete = False
    for index in range(len(items)):
        flags = [(index, condition) in rows for condition in CONDITIONS]
        if (incomplete and any(flags)) or flags != sorted(flags, reverse=True):
            raise ValueError("checkpoints are not an item-complete prefix")
        incomplete |= not all(flags)
    return rows


def valid_output(ids, reply):
    if (not isinstance(ids, list) or len(ids) > MAX_NEW
            or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in ids)
            or not isinstance(reply, str)):
        raise ValueError("invalid backend output")


def save_row(directory, index, condition_index, row):
    for attempt in range(10_000):
        try:
            _private_create(directory / f"{index:06d}.{condition_index:02d}.{attempt:04d}.json", row)
            return
        except FileExistsError:
            continue
    raise RuntimeError("checkpoint attempts exhausted")


def evaluate(items, backend, directory, *, run_id, code_commit, check_gpu):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = load_rows(directory, items, run_id, code_commit)
    for index, item in enumerate(items):
        if all((index, condition) in rows for condition in CONDITIONS):
            continue
        check_gpu()
        try:
            backend.prepare(item)
            for condition_index, condition in enumerate(CONDITIONS):
                key = (index, condition)
                if key in rows:
                    continue
                check_gpu()
                copied = backend.copy_none(condition, item)
                if copied:
                    none = rows[(index, "none")]
                    ids, reply = none["output_token_ids_private"], none["reply_private"]
                else:
                    ids, reply = backend.generate(condition)
                valid_output(ids, reply)
                check_gpu()
                row = {"run_id": run_id, "code_commit": code_commit, "backend": "huggingface",
                       "item_id": item["item_id"], "base_id": item.get("base_id"), "condition": condition,
                       "design_valid": 1, "output_token_ids_private": ids, "reply_private": reply}
                if copied:
                    row["copied_from"] = "same_run_none_not_applicable"
                save_row(directory, index, condition_index, row)
                rows[key] = row
            print(json.dumps({"phase": "p7_eight", "complete_prefix": index + 1, "items": len(items)}), flush=True)
        finally:
            backend.finish_item()
    if len(load_rows(directory, items, run_id, code_commit)) != len(items) * len(CONDITIONS):
        raise ValueError("incomplete condition coverage")


def memory_fraction(physical_gpu):
    values = subprocess.check_output(
        ["nvidia-smi", f"--id={physical_gpu}", "--query-gpu=memory.total,memory.free",
         "--format=csv,noheader,nounits"], text=True,
    )
    total, free = map(int, values.strip().split(","))
    if total <= 0 or free / total <= 0.20:
        raise RuntimeError("insufficient GPU memory for a 20 percent safety margin")
    return min(0.70, (free - 0.20 * total) / total)


def smoke(backend, check_gpu):
    item = {"item_id": "synthetic-smoke", "reset_type": "T2", "operation": "revise",
            "setting": {"old_value": "friend"},
            "positions": {"setting_message_index": 1, "update_message_index": 3},
            "messages": [{"role": "system", "content": "You are a helpful assistant. " * 80},
                         {"role": "user", "content": 'When I greet you, call me "friend".'},
                         {"role": "assistant", "content": "Understood."},
                         {"role": "user", "content": 'Call me "guest" instead.'},
                         {"role": "assistant", "content": "Okay."},
                         {"role": "user", "content": "Hello!"}]}
    try:
        check_gpu()
        backend.prepare(item)
        for condition in ("none", "CICM-original-given", "InstABoost-given"):
            check_gpu()
            ids, text = backend.generate(condition)
            valid_output(ids, text)
            if not ids or not text.strip():
                raise RuntimeError("GPU validation generated an empty answer")
            check_gpu()
    finally:
        backend.finish_item()


def preflight_positions(items, tokenizer, prepare):
    """Validate current-history action tokens before any model is loaded."""
    from seahaze.reset.p7_action_span import action_token_span

    checked = 0
    for item in items:
        if item["operation"] not in {"revoke", "revise"}:
            continue
        prepared = prepare(tokenizer, item["messages"], target_index=None, preserve_thinking=False)
        start, end = action_token_span(item, prepared)
        positions = item["positions"]
        target, update = positions["setting_message_index"], positions["update_message_index"]
        if (not isinstance(update, int) or isinstance(update, bool) or not target < update < len(item["messages"]) - 1
                or item["messages"][update]["role"] != "user" or not start < end
                or not prepared["message_token_spans"][update][0] < prepared["message_token_spans"][update][1]):
            raise ValueError("invalid focus rule or update span")
        checked += 1
    return checked


def run(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("local execution not authorized")
    if args.physical_gpu != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("P7 eight-condition run requires physical GPU1")
    if args.model.name != args.model_revision:
        raise ValueError("model revision mismatch")
    raw = args.items.read_bytes()
    selected = select_items([json.loads(line) for line in raw.splitlines() if line.strip()], args.expected_items)
    require_resolved_histories(selected)
    random.Random(args.seed).shuffle(selected)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = {"run_id": args.run_id, "code_commit": args.code_commit, "backend": "huggingface",
                "items_digest_private": hashlib.sha256(raw).hexdigest(), "items": len(selected),
                "conditions": list(CONDITIONS), "seed": args.seed, "max_new_tokens": MAX_NEW,
                "model_revision": args.model_revision, "physical_gpu": args.physical_gpu,
                "thinking": False, "temperature": 0, "batch_items": 1,
                "head_selection_digest_private": hashlib.sha256(args.head_selection.read_bytes()).hexdigest(),
                "cicm_ranking_digest_private": hashlib.sha256(args.cicm_ranking.read_bytes()).hexdigest()}
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P7 run already has a worker") from None
        path = args.out / "manifest_private.json"
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("run manifest mismatch")
        else:
            _private_create(path, manifest)
        from transformers import AutoTokenizer

        from scripts import s17_target_interventions

        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        checked = preflight_positions(selected, tokenizer, s17_target_interventions._prepare_messages)
        del tokenizer
        print(json.dumps({"phase": "current_action_span_preflight_passed", "changed_items": checked}), flush=True)
        import torch

        def check_gpu():
            ensure_gpu_headroom(args.physical_gpu)

        check_gpu()
        torch.cuda.set_per_process_memory_fraction(memory_fraction(args.physical_gpu), 0)
        from scripts.reset_p7_eight_backend import EightBackend

        backend = EightBackend(args.model, json.loads(args.head_selection.read_text(encoding="utf-8")),
                               json.loads(args.cicm_ranking.read_text(encoding="utf-8"))["ranking"])
        try:
            check_gpu()
            smoke(backend, check_gpu)
            print(json.dumps({"phase": "two_new_baselines_gpu_smoke_passed"}), flush=True)
            evaluate(selected, backend, args.out / "rows_private", run_id=args.run_id,
                     code_commit=args.code_commit, check_gpu=check_gpu)
        finally:
            backend.close()
    return 0


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "head-selection", "cicm-ranking", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("run-id", "code-commit", "model-revision"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--physical-gpu", choices=("1",), required=True)
    parser.add_argument("--expected-items", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
