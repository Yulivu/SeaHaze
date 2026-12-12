#!/usr/bin/env python3
"""Deadline-guarded Mistral generation on the retained dev3 change items.

Generation checkpoints are separate from the required two-judge evaluation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

from scripts.reset_active_rejudge import private_create
CONDITIONS = ("none", "v4-given", "CICM-extended-given", "v-steer-given-whole")


def build(behavior, out, commit):
    raw = (behavior / "items_private.json").read_bytes()
    source = json.loads((behavior / "manifest_private.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != source["items_digest"]:
        raise ValueError("source item digest mismatch")
    items = json.loads(raw)["items"]
    chosen = [item for item in items if item["operation"] in {"revoke", "revise"}]
    if len(items) != 441 or len(chosen) != 173 or len({item["item_id"] for item in chosen}) != 173:
        raise ValueError("retained change item coverage mismatch")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("full code commit required")
    from seahaze.reset.input_guard import require_resolved_histories

    require_resolved_histories(chosen)
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    private_create(out / "items_private.json", {"items": chosen})
    manifest = {"stage": "mistral_p4_generation_only", "commit": commit, "items": len(chosen),
                "conditions": list(CONDITIONS),
                "items_digest": hashlib.sha256((out / "items_private.json").read_bytes()).hexdigest(),
                "source_items_digest": source["items_digest"], "vsteer_span": "whole_rule",
                "head_calibration": "three_fixed_synthetic_dialogues_not_dev_or_sealed",
                "judgment": "not_yet_run"}
    private_create(out / "manifest_private.json", manifest)
    return manifest


def request_item(root, directory, index, gpu):
    files = sorted(directory.glob(f"{index:06d}.*.json"))
    if len(files) != len(CONDITIONS):
        raise ValueError("cannot publish incomplete item")
    path = root / f"publish_request_mistral_p4_gpu{gpu}_item{index:06d}.json"
    payload = {"paths": [str(p) for p in files]}
    if path.exists():
        if json.loads(path.read_bytes()) != payload:
            raise ValueError("existing publish request differs")
    else:
        private_create(path, payload)


def hook_unsupported(exc):
    text = str(exc).lower()
    if isinstance(exc, NotImplementedError):
        return True
    return (isinstance(exc, (ValueError, RuntimeError, AttributeError))
            and any(x in text for x in ("attention", "hook", "attn_implementation"))
            and any(x in text for x in ("unsupported", "not supported", "not implemented", "unknown")))


def checkpoints(directory, items, manifest, model_revision, gpu):
    from scripts.reset_p7_eight_main import valid_output

    rows = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{2})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected Mistral checkpoint")
        index, number = map(int, match.groups()[:2])
        if index >= len(items) or index % 2 != gpu or number >= len(CONDITIONS):
            raise ValueError("Mistral checkpoint index mismatch")
        row = json.loads(path.read_bytes())
        condition = CONDITIONS[number]
        if (row.get("item_id") != items[index]["item_id"] or row.get("condition") != condition
                or row.get("items_digest") != manifest["items_digest"] or row.get("code_commit") != manifest["commit"]
                or row.get("model_revision") != model_revision or (index, condition) in rows):
            raise ValueError("Mistral checkpoint provenance mismatch")
        if row.get("skipped") is True:
            if condition != "v4-given" or not row.get("reason"):
                raise ValueError("invalid skipped Mistral condition")
        else:
            valid_output(row.get("output_token_ids_private"), row.get("reply_private"))
        rows[index, condition] = row
    return rows


def evaluate(items, manifest, directory, model_revision, gpu, backend, check, root, v4_skip=None):
    from scripts.reset_p7_eight_main import valid_output

    rows = checkpoints(directory, items, manifest, model_revision, gpu)
    for index in range(gpu, len(items), 2):
        if all((index, condition) in rows for condition in CONDITIONS):
            request_item(root, directory, index, gpu)
            continue
        check()
        try:
            backend.prepare(items[index])
            for number, condition in enumerate(CONDITIONS):
                if (index, condition) in rows:
                    continue
                check()
                skip = v4_skip if condition == "v4-given" else None
                if skip is None:
                    try:
                        ids, reply = backend.generate(condition)
                        valid_output(ids, reply)
                    except Exception as exc:
                        if condition != "v4-given" or not hook_unsupported(exc):
                            raise
                        skip = f"v4 attention hook unsupported: {type(exc).__name__}"
                check()
                row = {"item_id": items[index]["item_id"], "condition": condition,
                       "items_digest": manifest["items_digest"], "code_commit": manifest["commit"],
                       "model_revision": model_revision, "backend": "huggingface"}
                if skip:
                    row.update(skipped=True, reason=skip)
                else:
                    row.update(output_token_ids_private=ids, reply_private=reply)
                for attempt in range(10000):
                    try:
                        private_create(directory / f"{index:06d}.{number:02d}.{attempt:04d}.json", row)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise RuntimeError("checkpoint attempts exhausted")
                rows[index, condition] = row
            request_item(root, directory, index, gpu)
            print(json.dumps({"gpu": gpu, "completed_item": index}), flush=True)
        finally:
            backend.finish_item()
    if len(rows) != len(range(gpu, len(items), 2)) * len(CONDITIONS):
        raise ValueError("shard generation incomplete")


def infer(args):
    import pynvml
    import torch
    from scripts import reset_dev3_given_backend as given, reset_p13_backend as p13, s12_vsteer
    from scripts import reset_mistral_tokenization, s17_target_interventions
    from scripts.reset_active_rejudge import ExternalUseGuard
    from scripts.reset_core3_pilot_coordinator import infrastructure, infrastructure_alive
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_p7_eight_main import memory_fraction, preflight_positions, valid_output
    from scripts.reset_p13_positions import given_spec
    from transformers import AutoTokenizer

    deadline = dt.datetime.fromisoformat(args.deadline)
    if (deadline.tzinfo is None or dt.datetime.now(dt.timezone.utc) >= deadline or not args.execute
            or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0)):
        raise RuntimeError("unauthorized Mistral worker or expired deadline")
    infra = infrastructure(args.root, deadline)
    if not infrastructure_alive(infra):
        raise RuntimeError("independent infrastructure unavailable")
    raw = (args.out / "items_private.json").read_bytes()
    manifest = json.loads((args.out / "manifest_private.json").read_bytes())
    items = json.loads(raw)["items"]
    if (hashlib.sha256(raw).hexdigest() != manifest["items_digest"] or len(items) != 173
            or manifest["conditions"] != list(CONDITIONS)):
        raise ValueError("Mistral input manifest mismatch")
    # Both the intervention backend and V-Steer calibration share this module.
    # The adapter uses native chat tokens and fails closed on alignment changes.
    s17_target_interventions._prepare_messages = reset_mistral_tokenization.prepare_messages
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    if preflight_positions(items, tokenizer, reset_mistral_tokenization.prepare_messages) != len(items):
        raise ValueError("Mistral position preflight incomplete")
    for item in items:
        prepared = reset_mistral_tokenization.prepare_messages(
            tokenizer, item["messages"], target_index=None, preserve_thinking=False)
        given_spec(item, prepared, "SA-1")
    del tokenizer
    print(json.dumps({"native_token_preflight": len(items)}), flush=True)

    class WholeRuleBackend(given.GivenBackend):
        def generate(self, condition):
            if condition != "v-steer-given-whole":
                return super().generate(condition)
            update, old = self.rule["update"], self.rule["msg"]
            length = len(self.base["full_ids"])
            return s12_vsteer._vsteer_generate(self.model, self.tokenizer, self.base, self.selected_heads,
                s12_vsteer._span_mask(length, update[0], update[-1] + 1),
                s12_vsteer._span_mask(length, old[0], old[-1] + 1), self.eos, p13.MAX_NEW)

    directory = args.out / f"gpu{args.gpu}"
    directory.mkdir(mode=0o700, exist_ok=True)
    rows_dir = directory / "rows_private"
    rows_dir.mkdir(mode=0o700, exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {"model_path": str(args.model), "model_revision": args.model.name,
                    "items_digest": manifest["items_digest"], "commit": manifest["commit"]}
        identity_path = directory / "model_identity_private.json"
        if identity_path.exists():
            if json.loads(identity_path.read_bytes()) != identity:
                raise ValueError("resumed Mistral model identity changed")
        else:
            private_create(identity_path, identity)
        guard, sharing = MemoryGuard(args.gpu), ExternalUseGuard(args.gpu, pynvml)
        if not sharing.safe():
            raise RuntimeError("another GPU process is computing")
        def check():
            if dt.datetime.now(dt.timezone.utc) >= deadline or not infrastructure_alive(infra):
                raise RuntimeError("deadline or independent infrastructure")
            ensure_gpu_headroom(args.gpu)
        check()
        torch.cuda.set_per_process_memory_fraction(memory_fraction(args.gpu), 0)
        guard.thread.start()
        sharing.thread.start()
        backend = None
        try:
            backend = WholeRuleBackend(args.model, calibration_dir=directory, calibration_span="whole_rule")
            smoke = {**given.synthetic_calibration()[0], "operation": "revise", "reset_type": "T2"}
            v4_skip = None
            try:
                check()
                backend.prepare(smoke)
                for condition in CONDITIONS:
                    check()
                    try:
                        ids, reply = backend.generate(condition)
                    except Exception as exc:
                        if condition != "v4-given" or not hook_unsupported(exc):
                            raise
                        v4_skip = f"v4 attention hook unsupported: {type(exc).__name__}"
                        continue
                    valid_output(ids, reply)
                    if not ids or not reply.strip():
                        raise ValueError(f"empty synthetic {condition} output")
            finally:
                backend.finish_item()
            print(json.dumps({"gpu": args.gpu, "synthetic_smoke": "passed", "heads": backend.num_attention_heads,
                              "v4_skipped_reason": v4_skip}),
                  flush=True)
            evaluate(items, manifest, rows_dir, args.model.name, int(args.gpu), backend, check, args.root, v4_skip)
            complete = args.out / f"gpu{args.gpu}_complete.json"
            if not complete.exists():
                private_create(complete, {"items": len(range(int(args.gpu), 173, 2))})
        finally:
            if backend is not None:
                backend.close()
            guard.stop.set()
            sharing.done.set()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("build")
    prep.add_argument("--behavior", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--commit", required=True)
    run = sub.add_parser("infer")
    for name in ("root", "out", "model"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--gpu", choices=("0", "1"), required=True)
    run.add_argument("--deadline", required=True)
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if args.phase == "build":
        print(json.dumps(build(args.behavior, args.out, args.commit)), flush=True)
    else:
        infer(args)


if __name__ == "__main__":
    main()
