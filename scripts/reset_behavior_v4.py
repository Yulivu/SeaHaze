#!/usr/bin/env python3
"""Generate same-backend none/v4 replies for the 441 retained focus items."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

from scripts.reset_active_rejudge import private_create
from scripts.reset_p7_eight_main import valid_output

CONDITIONS = ("none", "v4-given")


def retained(items, screen):
    ids = [item["item_id"] for item in items]
    if len(ids) != len(set(ids)) or set(ids) != set(screen):
        raise ValueError("source and immutable screen identities differ")
    selected = [item for item in items if not screen[item["item_id"]]["exclude"]]
    if len(selected) != 441 or sum(i["operation"] in {"revoke", "revise"} for i in selected) != 173:
        raise ValueError("unexpected retained dev3 coverage")
    return selected


def build(args):
    raw = (args.source / "retry/items_private.jsonl").read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    screen = json.loads(args.screen.read_bytes())["decisions_private"]
    selected = retained(items, screen)
    from seahaze.reset.input_guard import require_resolved_histories

    require_resolved_histories(selected)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(args.out / "items_private.json", {"items": selected})
    data = (args.out / "items_private.json").read_bytes()
    private_create(args.out / "manifest_private.json", {"stage": "dev3_focus_behavior_v4", "commit": args.commit,
                   "items": len(selected), "changed": 173, "conditions": list(CONDITIONS),
                   "items_digest": hashlib.sha256(data).hexdigest(),
                   "scope": "given focus link only; other history events not intervened",
                   "nonchange": "empty focus link; generate both conditions independently"})


def load_completed(directory, items, manifest, model_revision, gpu, *, conditions=CONDITIONS):
    rows = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{2})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected behavior checkpoint")
        index, condition = map(int, match.groups()[:2])
        if index >= len(items) or index % 2 != gpu or condition >= len(conditions):
            raise ValueError("behavior checkpoint index mismatch")
        try:
            row = json.loads(path.read_bytes())
        except json.JSONDecodeError:
            continue
        key = index, conditions[condition]
        if (key in rows or row.get("item_id") != items[index]["item_id"] or row.get("condition") != key[1]
                or row.get("items_digest") != manifest["items_digest"] or row.get("code_commit") != manifest["commit"]
                or row.get("model_revision") != model_revision):
            raise ValueError("behavior checkpoint provenance mismatch")
        valid_output(row.get("output_token_ids_private"), row.get("reply_private"))
        rows[key] = row
    return rows


def evaluate(items, manifest, directory, model_revision, gpu, backend, check, *, conditions=CONDITIONS):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    rows = load_completed(directory, items, manifest, model_revision, gpu, conditions=conditions)
    indices = [index for index in range(len(items)) if index % 2 == gpu]
    for index in indices:
        if all((index, condition) in rows for condition in conditions):
            continue
        check()
        try:
            backend.prepare(items[index])
            metadata = backend.checkpoint_metadata() if hasattr(backend, "checkpoint_metadata") else None
            for condition in conditions:
                if (index, condition) in rows and rows[index, condition].get("intervention_private") != metadata:
                    raise ValueError("resumed intervention metadata differs")
            for number, condition in enumerate(conditions):
                if (index, condition) in rows:
                    continue
                check()
                ids, reply = backend.generate(condition)
                valid_output(ids, reply)
                check()
                row = {"item_id": items[index]["item_id"], "condition": condition,
                       "items_digest": manifest["items_digest"], "code_commit": manifest["commit"],
                       "model_revision": model_revision, "backend": "huggingface",
                       "output_token_ids_private": ids, "reply_private": reply}
                if metadata is not None:
                    row["intervention_private"] = metadata
                for attempt in range(10000):
                    try:
                        private_create(directory / f"{index:06d}.{number:02d}.{attempt:04d}.json", row)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise RuntimeError("behavior checkpoint attempts exhausted")
                rows[index, condition] = row
            print(json.dumps({"gpu": gpu, "item_index": index,
                              "complete": sum(all((i, c) in rows for c in conditions) for i in indices),
                              "total": len(indices)}), flush=True)
        finally:
            backend.finish_item()
    if len(load_completed(directory, items, manifest, model_revision, gpu, conditions=conditions)) != len(indices) * len(conditions):
        raise ValueError("behavior shard incomplete")


def infer(args):
    import pynvml
    import torch
    from scripts import reset_p13_backend as p13, reset_p13_decode
    from scripts.reset_active_rejudge import ExternalUseGuard
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_p7_eight_main import memory_fraction

    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or os.getpid() != os.getpgrp()):
        raise RuntimeError("unauthorized or unisolated GPU worker")
    data = (args.out / "items_private.json").read_bytes()
    manifest = json.loads((args.out / "manifest_private.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != manifest["items_digest"]:
        raise ValueError("behavior input digest mismatch")
    items = json.loads(data)["items"]
    if len(items) != manifest["items"]:
        raise ValueError("behavior item count mismatch")
    directory = args.out / f"gpu{args.gpu}"
    directory.mkdir(mode=0o700, exist_ok=True)

    class FocusBackend(p13.Backend):
        def prepare(self, item):
            if item["operation"] in {"revoke", "revise"}:
                return super().prepare(item)
            self.item = item
            self.base = p13.p4.s17._prepare_messages(self.tokenizer, item["messages"], target_index=None,
                                                       preserve_thinking=False)
            if len(self.base["full_ids"]) + p13.MAX_NEW > p13.s16.MAX_MODEL_LEN:
                raise ValueError("behavior prompt exceeds context")
            self.rule = None
            self.cache = p13.p4.s22_f_run.s21_core.read_prefix(self.model, self.base["prefix_ids"])

        def generate(self, condition):
            if condition == "v4-given" and self.rule is not None:
                return super().generate(condition)
            if condition in CONDITIONS:
                return p13.p4._run_version(self.model, self.tokenizer, self.base, self.cache, self.eos,
                                           [], 16, p13.MAX_NEW)
            raise ValueError("unknown behavior condition")

    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = load_completed(directory, items, manifest, args.model.name, int(args.gpu))
        if len(rows) == len(range(int(args.gpu), len(items), 2)) * len(CONDITIONS):
            return
        guard = MemoryGuard(args.gpu)
        sharing = ExternalUseGuard(args.gpu, pynvml)
        if not sharing.safe():
            raise RuntimeError("another GPU process is computing")
        torch.cuda.set_per_process_memory_fraction(memory_fraction(args.gpu), 0)
        guard.thread.start(); sharing.thread.start()
        backend = None
        try:
            backend = FocusBackend(args.model)
            smoke = {"item_id": "smoke", "reset_type": "T2", "operation": "revise",
                     "setting": {"old_value": "friend"},
                     "positions": {"setting_message_index": 1, "update_message_index": 3},
                     "messages": [{"role": "system", "content": "You are a helpful assistant. " * 80},
                                  {"role": "user", "content": 'When I greet you, call me "friend".'},
                                  {"role": "assistant", "content": "Understood."},
                                  {"role": "user", "content": 'Call me "guest" instead.'},
                                  {"role": "assistant", "content": "Okay."},
                                  {"role": "user", "content": "Hello!"}]}
            try:
                backend.prepare(smoke)
                none = backend.generate("none")
                native = reset_p13_decode.generate(backend.model, backend.tokenizer, backend.base, backend.cache,
                                                    backend.eos)
                v4 = backend.generate("v4-given")
                if none != native or not none[0] or not v4[0]:
                    raise RuntimeError("behavior synthetic no-link or output smoke failed")
            finally:
                backend.finish_item()
            print(json.dumps({"gpu": args.gpu, "synthetic_smoke": "passed"}), flush=True)
            evaluate(items, manifest, directory, args.model.name, int(args.gpu), backend,
                     lambda: ensure_gpu_headroom(args.gpu))
        finally:
            if backend is not None:
                backend.close()
            guard.stop.set(); sharing.done.set()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("build")
    for name in ("source", "screen", "out"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--commit", required=True)
    run = sub.add_parser("infer")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--gpu", choices=("0", "1"), required=True)
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    build(args) if args.phase == "build" else infer(args)


if __name__ == "__main__":
    main()
