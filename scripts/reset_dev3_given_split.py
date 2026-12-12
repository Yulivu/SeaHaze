#!/usr/bin/env python3
"""Parallelize the remaining given-position shard without overwriting checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts import reset_dev3_given_backend as given
from scripts import reset_p13_changed_main as changed
from scripts.reset_dev3_gpu_handoff import validate_manifests
from scripts.reset_dev3_gpu_handoff_controller import alive, identity
from scripts.reset_fresh_generate_stage import MemoryGuard, private_write
from scripts.reset_p7_eight_main import memory_fraction, valid_output
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom
from seahaze.reset.input_guard import require_resolved_histories


def load_items(given_dir, model_revision, commit):
    raw = (given_dir / "eligible_items_private.jsonl").read_bytes()
    selection = json.loads((given_dir / "selection_manifest_private.json").read_bytes())
    manifest = json.loads((given_dir / "run" / "manifest_private.json").read_bytes())
    validate_manifests(selection, manifest, raw, commit=commit,
                       model_revision=model_revision, source_gpu="0")
    changed.CONDITIONS = given.CONDITIONS
    items = changed.changed_items([json.loads(line) for line in raw.splitlines() if line.strip()],
                                  expected_total=selection["changed_eligible"],
                                  expected_changed=selection["changed_eligible"])
    require_resolved_histories(items)
    random.Random(manifest["seed"]).shuffle(items)
    return items, manifest


def slice_rows(directory, items, start, run_id, commit):
    rows = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{2})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected split checkpoint filename")
        index, number = map(int, match.groups()[:2])
        if not start <= index < len(items) or number >= len(given.CONDITIONS):
            raise ValueError("split checkpoint index out of range")
        try:
            row = json.loads(path.read_bytes())
        except json.JSONDecodeError:
            continue
        condition = given.CONDITIONS[number]
        if (row.get("item_id") != items[index]["item_id"] or row.get("condition") != condition
                or row.get("run_id") != run_id or row.get("code_commit") != commit
                or row.get("backend") != "huggingface"):
            raise ValueError("split checkpoint provenance mismatch")
        valid_output(row.get("output_token_ids_private"), row.get("reply_private"))
        key = index, condition
        if key in rows:
            raise ValueError("duplicate split checkpoint")
        rows[key] = path
    return rows


def merge_order(rows):
    return sorted(rows.items(), key=lambda item: (item[0][0], given.CONDITIONS.index(item[0][1])))


def worker(args):
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "1" or os.getpid() != os.getpgrp()
            or os.getpid() != os.getsid(0) or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"):
        raise RuntimeError("split worker requires authorized GPU1 session")
    from transformers import AutoTokenizer

    from scripts import s17_target_interventions

    items, manifest = load_items(args.root / "given_gpu0", args.model.name, args.code_commit)
    if not 0 < args.start < len(items):
        raise ValueError("invalid split boundary")
    directory = args.split / "rows_private"
    directory.mkdir(mode=0o700)
    private_write(args.split / "manifest_private.json", {
        "stage": "given_eight_split", "source_gpu": "0", "execution_gpu": "1", "start_index": args.start,
        "items": len(items), "conditions": list(given.CONDITIONS), "code_commit": args.code_commit,
        "split_code_commit": args.split_commit, "source_run_id": manifest["run_id"],
    })
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    changed.preflight(items[args.start:], tokenizer, s17_target_interventions._prepare_messages)
    del tokenizer
    import torch

    guard = MemoryGuard("1")
    guard.thread.start()
    try:
        def check():
            ensure_gpu_headroom("1")

        check()
        torch.cuda.set_per_process_memory_fraction(memory_fraction("1"), 0)
        backend = given.GivenBackend(args.model, calibration_dir=args.root / "given_gpu0")
        try:
            changed.smoke(backend, check)
            print(json.dumps({"phase": "split_smoke_passed", "start": args.start}), flush=True)
            for index in range(args.start, len(items)):
                item = items[index]
                try:
                    check()
                    backend.prepare(item)
                    for number, condition in enumerate(given.CONDITIONS):
                        check()
                        ids, reply = backend.generate(condition)
                        valid_output(ids, reply)
                        check()
                        row = {"run_id": manifest["run_id"], "code_commit": args.code_commit,
                               "backend": "huggingface", "item_id": item["item_id"], "base_id": item["base_id"],
                               "condition": condition, "output_token_ids_private": ids, "reply_private": reply}
                        _private_create(directory / f"{index:06d}.{number:02d}.0000.json", row)
                    print(json.dumps({"phase": "split_item_complete", "index": index}), flush=True)
                finally:
                    backend.finish_item()
        finally:
            backend.close()
    finally:
        guard.stop.set()
    rows = slice_rows(directory, items, args.start, manifest["run_id"], args.code_commit)
    if len(rows) != (len(items) - args.start) * len(given.CONDITIONS):
        raise ValueError("split output incomplete")


def stop_own(pid):
    if alive(pid):
        os.killpg(pid, signal.SIGTERM)
        for _ in range(120):
            if not alive(pid):
                return
            time.sleep(1)
        raise RuntimeError("worker did not stop")


def sentry(args):
    while alive(args.controller):
        time.sleep(2)
    # Only processes carrying the unique split path can be this split's helper.
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        pid = int(process.name)
        try:
            if (pid != os.getpid() and identity(pid, "worker", args.split)
                    and os.getpgid(pid) == pid):
                stop_own(pid)
        except ProcessLookupError:
            continue
    if identity(args.old_worker, "scripts.reset_dev3_given_run", args.root / "given_gpu0"):
        os.kill(args.old_worker, signal.SIGCONT)
    if identity(args.supervisor, "scripts.reset_dev3_complete_queue", args.root):
        os.kill(args.supervisor, signal.SIGCONT)


def run(args):
    root = args.root
    state = json.loads((root / "result_status.json").read_bytes())
    if (state.get("stage") != "given_eight" or state.get("workers_complete", {}).get("given_gpu1") != 0
            or state.get("workers", {}).get("given_gpu0", {}).get("pid") != args.old_worker
            or not identity(args.supervisor, "scripts.reset_dev3_complete_queue", root)
            or not identity(args.old_worker, "scripts.reset_dev3_given_run", root / "given_gpu0")
            or os.getpgid(args.old_worker) != args.old_worker):
        raise RuntimeError("original queue identity or stage mismatch")
    items, manifest = load_items(root / "given_gpu0", args.model.name, args.code_commit)
    run_dir = root / "given_gpu0" / "run" / "rows_private"
    rows = changed.checkpoints(run_dir, items, manifest["run_id"], args.code_commit)
    prefix = len(rows) // len(given.CONDITIONS)
    start = prefix + (len(items) - prefix + 1) // 2
    if start >= len(items):
        raise RuntimeError("not enough remaining work to split")
    args.split.mkdir(mode=0o700)
    private_write(args.split / "assignment_private.json", {"start": start, "items": len(items),
                  "original_checkpoint_count": len(rows), "code_commit": args.code_commit,
                  "split_code_commit": args.split_commit})
    script = str(Path(__file__).resolve())
    common = ["--root", str(root), "--split", str(args.split), "--model", str(args.model),
              "--code-commit", args.code_commit, "--split-commit", args.split_commit]
    sentry_command = [sys.executable, script, "sentry", *common, "--controller", str(os.getpid()),
                      "--supervisor", str(args.supervisor), "--old-worker", str(args.old_worker)]
    with (args.split / "sentry.log").open("x") as log:
        subprocess.Popen(sentry_command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", RESET_ALLOW_LOCAL_MODEL="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    helper_command = [sys.executable, script, "worker", *common, "--start", str(start)]
    held = False
    try:
        with (args.split / "worker.log").open("x") as log:
            helper = subprocess.Popen(helper_command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            private_write(args.split / "worker_launch_private.json", {"pid": helper.pid, "start": start})
            while True:
                state = json.loads((root / "result_status.json").read_bytes())
                if state.get("stage") != "given_eight" or not alive(args.old_worker):
                    stop_own(helper.pid)
                    raise RuntimeError("original given worker or stage changed")
                rows = changed.checkpoints(run_dir, items, manifest["run_id"], args.code_commit)
                prefix = len(rows) // len(given.CONDITIONS)
                exit_code = helper.poll()
                if exit_code is not None and exit_code != 0:
                    raise RuntimeError(f"split worker failed: {exit_code}")
                if exit_code is None and prefix >= start - 1 and not held:
                    os.kill(args.old_worker, signal.SIGSTOP)
                    held = True
                if exit_code == 0 and held:
                    os.kill(args.old_worker, signal.SIGCONT)
                    held = False
                if exit_code == 0 and prefix >= start:
                    break
                time.sleep(2)
        if not identity(args.supervisor, "scripts.reset_dev3_complete_queue", root):
            raise RuntimeError("supervisor identity changed")
        os.kill(args.supervisor, signal.SIGSTOP)
        stop_own(args.old_worker)
        existing = changed.checkpoints(run_dir, items, manifest["run_id"], args.code_commit)
        extra = slice_rows(args.split / "rows_private", items, start, manifest["run_id"], args.code_commit)
        if len(extra) != (len(items) - start) * len(given.CONDITIONS):
            raise ValueError("split checkpoint coverage incomplete")
        added = 0
        for key, source in merge_order(extra):
            if key in existing:
                continue
            index, condition = key
            number = given.CONDITIONS.index(condition)
            for attempt in range(10000):
                try:
                    os.link(source, run_dir / f"{index:06d}.{number:02d}.{attempt:04d}.json")
                    break
                except FileExistsError:
                    continue
            else:
                raise RuntimeError("checkpoint filename attempts exhausted")
            added += 1
        final = changed.checkpoints(run_dir, items, manifest["run_id"], args.code_commit)
        if len(final) != len(items) * len(given.CONDITIONS):
            raise ValueError("merged checkpoint coverage incomplete")
        private_write(args.split / "merge_private.json", {"added": added, "source_gpu": "1",
                      "original_gpu": "0", "start_index": start, "total": len(final)})
    finally:
        if held and identity(args.old_worker, "scripts.reset_dev3_given_run", root / "given_gpu0"):
            os.kill(args.old_worker, signal.SIGCONT)
        if identity(args.supervisor, "scripts.reset_dev3_complete_queue", root):
            os.kill(args.supervisor, signal.SIGCONT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "worker", "sentry"))
    for name in ("root", "split", "model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--split-commit", required=True)
    for name in ("start", "controller", "supervisor", "old-worker"):
        parser.add_argument(f"--{name}", type=int)
    args = parser.parse_args()
    {"run": run, "worker": worker, "sentry": sentry}[args.mode](args)


if __name__ == "__main__":
    main()
