#!/usr/bin/env python3
# ruff: noqa: E501, I001, E702
"""Generate interventions from held-out predicted pairs, without gold positions."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

from scripts.reset_active_rejudge import private_create
from scripts.reset_behavior_v4 import evaluate, load_completed
from scripts.reset_pair_report import crossfit, load_rows

CONDITIONS = ("v4-selected", "CICM-selected")


def selection(item, row):
    best = row["best"]
    if not row["accepted"]:
        return None
    if best is None:
        raise ValueError("accepted pair has no prediction")
    old, update = best["old_index"], best["update_index"]
    messages = item["messages"]
    if (type(old) is not int or type(update) is not int or not 0 <= old < update < len(messages) - 1
            or messages[old].get("role") != "user" or messages[update].get("role") != "user"):
        raise ValueError("selected pair has invalid message positions")
    return {"old_index": old, "update_index": update}


def build(args):
    source = (args.behavior / "items_private.json").read_bytes()
    source_manifest = json.loads((args.behavior / "manifest_private.json").read_bytes())
    if hashlib.sha256(source).hexdigest() != source_manifest["items_digest"]:
        raise ValueError("behavior source digest mismatch")
    items = json.loads(source)["items"]
    if len(items) != 441 or len({item["item_id"] for item in items}) != 441:
        raise ValueError("behavior source coverage mismatch")
    by_id = {item["item_id"]: item for item in items}
    jobs, rows, pool_manifest = load_rows(args.pool)
    crossfit(rows)
    frozen = json.loads((args.report / "pair_selection_private.json").read_bytes())["rows"]
    if rows != frozen:
        raise ValueError("frozen cross-fit selection differs from scored pool")
    selected = []
    for job, row in zip(jobs, rows, strict=True):
        item = by_id.get(job["item_id"])
        if item is None or item["operation"] != row["operation"]:
            raise ValueError("pair and source identities differ")
        selected.append({**item, "selected_pair_private": selection(item, row),
                         "selection_fold": row["fold"], "selection_threshold": row["threshold"]})
    if len(selected) != 293 or sum(item["operation"] in {"revoke", "revise"} for item in selected) != 173:
        raise ValueError("unexpected selected task coverage")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    private_create(args.out / "items_private.json", {"items": selected})
    private_create(args.out / "manifest_private.json", {"stage": "pair_selected_generation", "commit": args.commit,
                   "items": len(selected), "conditions": list(CONDITIONS),
                   "items_digest": hashlib.sha256((args.out / "items_private.json").read_bytes()).hexdigest(),
                   "pair_jobs_digest": pool_manifest["jobs_digest"],
                   "scope": "cross-fitted selected user-message pair; no gold position or operation used in intervention",
                   "old_action_span": "model attention auto-span on selected old message, all full-attention heads",
                   "rejected_pair": "independent same-backend no-link generation"})


def selected_rule(pair, messages, prepared, auto_span):
    """Build an intervention only from selected indices, tokenization and automatic span."""
    if pair is None:
        return None
    old, update = pair["old_index"], pair["update_index"]
    if (type(old) is not int or type(update) is not int or not 0 <= old < update < len(messages) - 1
            or messages[old]["role"] != "user" or messages[update]["role"] != "user"):
        raise ValueError("invalid selected rule positions")
    start, end = prepared["message_token_spans"][old]
    low, high = auto_span
    if type(low) is not int or type(high) is not int or not start <= low < high <= end:
        raise ValueError("automatic span outside selected message")
    update_start, update_end = prepared["message_token_spans"][update]
    if not update_start < update_end:
        raise ValueError("empty selected update span")
    return {"rule_index": old, "update_index": update, "msg": list(range(start, end)),
            "action": list(range(low, high)), "update": list(range(update_start, update_end))}


def infer(args):
    physical = args.physical_gpu or args.gpu
    import pynvml
    import torch
    from scripts import reset_p13_backend as p13, reset_p13_decode, s26_detect38, s29_methods, s31_version
    from scripts.reset_active_rejudge import ExternalUseGuard
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_p7_eight_main import memory_fraction

    if (not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != physical or os.getpid() != os.getpgrp()):
        raise RuntimeError("unauthorized or unisolated selected-pair worker")
    data = (args.out / "items_private.json").read_bytes()
    manifest = json.loads((args.out / "manifest_private.json").read_bytes())
    if hashlib.sha256(data).hexdigest() != manifest["items_digest"] or manifest["conditions"] != list(CONDITIONS):
        raise ValueError("selected-pair input digest or condition mismatch")
    items = json.loads(data)["items"]
    allowed = ({int(x) for x in json.loads(args.indices.read_bytes())} if args.indices
               else {i for i in range(len(items)) if i % 2 == int(args.gpu)})
    if any(i < 0 or i >= len(items) for i in allowed):
        raise ValueError("index list outside item range")
    if len(items) != manifest["items"]:
        raise ValueError("selected-pair item count mismatch")
    directory = args.out / f"gpu{args.gpu}"
    directory.mkdir(mode=0o700, exist_ok=True)

    class Backend(p13.Backend):
        def __init__(self, model):
            super().__init__(model)
            if int(self.structure["num_attention_heads"]) != s29_methods.HEADS_PER_LAYER:
                raise ValueError("CICM implementation head count mismatch")
            self.full_layers = sorted(p13.s16.CTX["full_layers"])
            self.heads = [(layer, head) for layer in self.full_layers
                          for head in range(int(self.structure["num_attention_heads"]))]
            self.extended_heads = {layer: set(range(int(self.structure["num_attention_heads"])))
                                   for layer in self.full_layers}
            s29_methods.MAX_NEW = p13.MAX_NEW

        def prepare(self, item):
            self.base = p13.p4.s17._prepare_messages(self.tokenizer, item["messages"], target_index=None,
                                                       preserve_thinking=False)
            if len(self.base["full_ids"]) + p13.MAX_NEW > p13.s16.MAX_MODEL_LEN:
                raise ValueError("selected prompt exceeds context")
            pair = item["selected_pair_private"]
            self.rule = None
            if pair is not None:
                target = pair["old_index"]
                if type(target) is not int or not 0 <= target < len(item["messages"]) - 1:
                    raise ValueError("invalid predicted target")
                span, _attention, _generated = s26_detect38._capture_auto_full(
                    self.model, self.tokenizer, self.base, self.base["message_token_spans"][target],
                    self.heads, max_new=8)
                self.rule = selected_rule(pair, item["messages"], self.base, tuple(map(int, span)))
            self.cache = p13.p4.s22_f_run.s21_core.read_prefix(self.model, self.base["prefix_ids"])

        def generate(self, condition):
            if condition == "v4-selected":
                links = [] if self.rule is None else [s31_version.make_link(self.rule, math.exp(4))]
                return p13.p4._run_version(self.model, self.tokenizer, self.base, self.cache,
                                           self.eos, links, 16, p13.MAX_NEW)
            if condition != "CICM-selected":
                raise ValueError("unknown selected-pair condition")
            if self.rule is None:
                return reset_p13_decode.generate(self.model, self.tokenizer, self.base, self.cache, self.eos)
            spans = s29_methods._capture_spans(self.base, [self.rule])
            store = s29_methods._capture_logit_store(self.model, self.base, spans, prefix_cache=self.cache)
            bias = s29_methods._cicm_bias(prepared=self.base, rules=[self.rule], logit_store=store,
                multiplier=8, selected_heads=self.extended_heads, full_layers=self.full_layers)
            return s29_methods._decode_cicm(self.model, self.tokenizer, self.base, bias, self.eos,
                                             base_cache=self.cache, last_only=False)

        def checkpoint_metadata(self):
            if self.rule is None:
                return {"selected_pair": None, "auto_action_span": None}
            return {"selected_pair": {"old_index": self.rule["rule_index"],
                                      "update_index": self.rule["update_index"]},
                    "auto_action_span": [self.rule["action"][0], self.rule["action"][-1] + 1]}

    with (directory / f"run_{args.label}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = load_completed(directory, items, manifest, args.model.name, int(args.gpu), conditions=CONDITIONS)
        if len(completed) == len(range(int(args.gpu), len(items), 2)) * len(CONDITIONS):
            return
        guard, sharing = MemoryGuard(physical), ExternalUseGuard(physical, pynvml)
        if not sharing.safe():
            raise RuntimeError("another GPU process is computing")
        torch.cuda.set_per_process_memory_fraction(memory_fraction(physical), 0)
        guard.thread.start(); sharing.thread.start()
        backend = None
        try:
            backend = Backend(args.model)
            smoke = {"selected_pair_private": {"old_index": 1, "update_index": 3},
                     "messages": [{"role": "system", "content": "You are a helpful assistant. " * 80},
                                  {"role": "user", "content": 'When I greet you, call me "friend".'},
                                  {"role": "assistant", "content": "Understood."},
                                  {"role": "user", "content": 'Call me "guest" instead.'},
                                  {"role": "assistant", "content": "Okay."},
                                  {"role": "user", "content": "Hello!"}]}
            try:
                backend.prepare(smoke)
                if not all(backend.generate(condition)[0] for condition in CONDITIONS):
                    raise RuntimeError("selected-pair synthetic generation smoke failed")
            finally:
                backend.finish_item()
            print(json.dumps({"gpu": args.gpu, "synthetic_smoke": "passed"}), flush=True)
            evaluate(items, manifest, directory, args.model.name, int(args.gpu), backend,
                     lambda: ensure_gpu_headroom(physical), conditions=CONDITIONS)
        finally:
            if backend is not None:
                backend.close()
            guard.stop.set(); sharing.done.set()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("build")
    for name in ("behavior", "pool", "report", "out"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--commit", required=True)
    run = sub.add_parser("infer")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--gpu", choices=("0", "1"), required=True)
    run.add_argument("--execute", action="store_true")
    run.add_argument("--indices", type=Path)
    run.add_argument("--physical-gpu", choices=("0", "1"))
    run.add_argument("--label", default="main")
    args = parser.parse_args()
    build(args) if args.phase == "build" else infer(args)


if __name__ == "__main__":
    main()
