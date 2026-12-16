#!/usr/bin/env python3
"""Task 2 follow-up: confidence-spread CICM on dev3+core3.

Runs the CICM-spread control requested before the Task 3 attention sweep, using
the existing Task 2 plan online-chain candidates (dev3+core3) and the exact
v1-maxnorm weights ``w_l = confidence_l / max(confidence)``.  Scope is the
content-class revoke items (T1/T8) and the keep probes; no-chain items are not
generated here and fall back to the existing ``none`` rows in the report.

For every candidate link, CICM-extended head bias (multiplier=8, all full
layers/heads) is computed from the candidate's (update, old action) logits,
multiplied by ``w_l``, added to the update span, and subtracted from the old
action span.  This mirrors Task 3 ``cicm_spread`` exactly, including revise
items, because CICM's own intervention applies the same bias on either
operation.  Candidate lists and maxnorm weights are identical to the Task 2
``v1-maxnorm`` rows.  Never prints item, question, or reply text; private rows
stay under ``--out``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

from scripts.dev3v2.p14b_core3 import MISTRAL, QWEN
from scripts.dev3v2.p14b_task2_spread import dump, load, probe_spec, valid_links

CONTENT_TYPES = {"T1", "T8"}


def selected(entry):
    subset = entry["subset"]
    item = entry["item"]
    if subset == "keep_probe":
        return True
    return (subset == "changed" and item.get("operation") == "revoke"
            and item.get("reset_type") in CONTENT_TYPES)


def build_backend(model, family):
    from scripts import reset_mistral_tokenization, s26_detect38, s29_methods
    from scripts import reset_p13_backend as p13
    from scripts import s16_attention as s16
    from scripts.reset_noninterference_backend import NoninterferenceBackend
    from seahaze.reset.p7_action_span import action_token_span

    class CicmSpreadBackend(NoninterferenceBackend):
        def __init__(self, model_path, *, model_family):
            super().__init__(model_path, model_family=model_family)
            try:
                self.heads = [(layer, head) for layer in self.full_layers
                              for head in range(self.num_attention_heads)]
            except BaseException:
                self.close()
                raise

        def _action_span(self, base, old, update):
            derived = copy.deepcopy(self.item)
            derived["positions"] = {
                **derived["positions"],
                "setting_message_index": old,
                "update_message_index": update,
            }
            try:
                return action_token_span(derived, base), False
            except ValueError:
                span, _attention, _generated = s26_detect38._capture_auto_full(
                    self.model, self.tokenizer, base,
                    base["message_token_spans"][old], self.heads, max_new=8)
                low, high = map(int, span)
                message_start, message_end = base["message_token_spans"][old]
                if not message_start <= low < high <= message_end:
                    raise ValueError("automatic action span outside candidate old message")
                return (low, high), True

        def prepare(self, item, links):
            if self.model_family == "qwen":
                base = p13.p4.s17._prepare_messages(
                    self.tokenizer, item["messages"], target_index=None,
                    preserve_thinking=False)
            else:
                base = reset_mistral_tokenization.prepare_messages(
                    self.tokenizer, item["messages"], target_index=None,
                    preserve_thinking=False)
            if len(base["full_ids"]) + p13.MAX_NEW > s16.MAX_MODEL_LEN:
                raise ValueError("cicm spread prompt exceeds generation context")
            if not links:
                raise ValueError("cicm spread item has no valid candidates")
            self.item = item
            self.base = base
            confs = [float(l.get("confidence", 0.0)) for l in links]
            denom = max(confs) if max(confs) > 0 else 1.0
            weights = [c / denom for c in confs]
            ordered = sorted(range(len(links)), key=lambda i: -weights[i])
            span_cache = {}
            entries = []
            for i in ordered:
                link = links[i]
                old, update = int(link["old"]), int(link["update"])
                key = (old, update)
                if key not in span_cache:
                    span_cache[key] = self._action_span(base, old, update)
                span, auto = span_cache[key]
                rule = {
                    "rule_index": old, "update_index": update,
                    "action": list(range(*span)),
                    "msg": list(range(*base["message_token_spans"][old])),
                    "update": list(range(*base["message_token_spans"][update])),
                }
                entries.append({
                    "rule": rule, "weight": float(weights[i]),
                    "confidence": confs[i],
                    "detector_prob": link.get("detector_prob"),
                    "old": old, "update": update,
                    "kind": link.get("kind"),
                    "correct": link.get("correct"),
                    "auto_action_span": bool(auto),
                    "action_span": list(span), "pair_index": len(entries),
                })
            self.entries = entries
            self.candidate_spans = [
                {k: e[k] for k in ("old", "update", "weight", "confidence",
                                   "detector_prob", "kind", "correct",
                                   "auto_action_span", "action_span")}
                for e in entries
            ]
            self.auto_span = any(e["auto_action_span"] for e in entries)
            self.logit_store = None
            self.cache = p13.p4.s22_f_run.s21_core.read_prefix(
                self.model, base["prefix_ids"])

        def _ensure_logit_store(self):
            if self.logit_store is None:
                spans = s29_methods._capture_spans(
                    self.base, [e["rule"] for e in self.entries])
                self.logit_store = s29_methods._capture_logit_store(
                    self.model, self.base, spans, prefix_cache=self.cache)
            return self.logit_store

        def _weighted_cicm_bias(self, logit_store):
            import torch
            key_len = len(self.base["full_ids"])
            output = {
                layer: torch.zeros(
                    (self.num_attention_heads, key_len),
                    dtype=torch.float32, device="cuda:0")
                for layer in self.full_layers
            }
            for entry in self.entries:
                w = min(1.0, max(0.0, float(entry["weight"])))
                if w <= 0:
                    continue
                name = f"p{entry['pair_index']}"
                current_span = tuple(
                    self.base["message_token_spans"][int(entry["update"])])
                old_span = tuple(entry["action_span"])
                for layer in self.full_layers:
                    beta = s29_methods._beta_for_pair(
                        logit_store[layer][name], 8) * w
                    output[layer][:, current_span[0]:current_span[1]] += beta[:, None]
                    output[layer][:, old_span[0]:old_span[1]] -= beta[:, None]
            return output

        def generate_spread(self):
            logit_store = self._ensure_logit_store()
            bias = self._weighted_cicm_bias(logit_store)
            return s29_methods._decode_cicm(
                self.model, self.tokenizer, self.base, bias, self.eos,
                base_cache=self.cache, last_only=False)

        def finish_item(self):
            super().finish_item()
            for name in ("entries", "candidate_spans", "auto_span", "logit_store"):
                if hasattr(self, name):
                    delattr(self, name)

    return CicmSpreadBackend(str(model), model_family=family)


def run(args):
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict

    plan = load(args.plan)
    entries = [e for e in plan["items"] if selected(e)]
    entries.sort(key=lambda e: e["item"]["item_id"])
    if args.shard_count > 1:
        entries = [e for i, e in enumerate(entries)
                   if i % args.shard_count == args.shard_index]
    if args.limit:
        entries = entries[:args.limit]
    if args.validate_only:
        print(json.dumps({
            "stage": "task2_cicm_spread_validate",
            "family": args.family, "selected": len(entries),
            "with_links": sum(1 for e in entries if valid_links(
                e["item"], e["candidate_links"])),
            "by_subset": {s: sum(1 for e in entries if e["subset"] == s)
                          for s in ("changed", "keep_probe")},
        }), flush=True)
        return

    model = QWEN if args.family == "qwen" else MISTRAL
    out = args.out / args.family
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    guard = MemoryGuard(str(args.gpu))
    guard.thread.start()
    started = time.time()
    done = 0
    try:
        ensure_gpu_headroom(str(args.gpu))
        backend = build_backend(model, args.family)
        ensure_gpu_headroom(str(args.gpu))
        try:
            for entry in entries:
                item = copy.deepcopy(entry["item"])
                iid = item["item_id"]
                row_path = out / f"{iid}.json"
                if row_path.exists():
                    continue
                links = valid_links(item, entry["candidate_links"])
                if not links:
                    raise ValueError("selected Task 2 CICM-spread item has no valid links")
                ensure_gpu_headroom(str(args.gpu))
                backend.prepare(item, links)
                try:
                    _, reply = backend.generate_spread()
                    if entry["subset"] == "keep_probe":
                        score = score_reply(reply, probe_spec(item))
                        pm = item["probe"]
                        row = {
                            "item_id": iid,
                            "source_item_id": pm["source_item_id"],
                            "dataset": entry["dataset"], "subset": entry["subset"],
                            "model": args.family, "condition": "cicm_spread",
                            "variant": "v1-maxnorm", "weighting": "maxnorm",
                            "probe_kind": pm["kind"],
                            "sibling_setting_id": pm["sibling_setting_id"],
                            "sibling_reset_type": pm["sibling_reset_type"],
                            "source_operation": item["operation"],
                            "source_reset_type": item["reset_type"],
                            "r_count": item["r_count"],
                            "positions": item["positions"],
                        }
                    else:
                        score = score_reply(reply, setting_spec_from_dict(item["setting"]))
                        row = {
                            "item_id": iid,
                            "dataset": entry["dataset"], "subset": entry["subset"],
                            "model": args.family, "condition": "cicm_spread",
                            "variant": "v1-maxnorm", "weighting": "maxnorm",
                            "operation": item["operation"],
                            "reset_type": item["reset_type"],
                            "r_count": item["r_count"],
                            "positions": item["positions"],
                        }
                    row.update({
                        "candidate_spans": backend.candidate_spans,
                        "n_candidates": len(backend.candidate_spans),
                        "auto_action_span": bool(backend.auto_span),
                        "reply": reply,
                        "gated": bool(score.gated_correct),
                        "raw": bool(score.raw_correct),
                        "valid": bool(score.valid),
                        "old_match": bool(score.old_match),
                        "new_match": bool(score.new_match),
                        "invalid_reason": score.invalid_reason,
                    })
                    dump(row_path, row)
                finally:
                    backend.finish_item()
                done += 1
                if done % 5 == 0 or done == len(entries):
                    now = time.time()
                    elapsed = max(now - started, 1e-9)
                    print(json.dumps({
                        "phase": "task2_cicm_spread", "family": args.family,
                        "done": done, "total": len(entries),
                        "elapsed_seconds": round(elapsed, 1),
                        "rows_per_min": round(done * 60.0 / elapsed, 2),
                    }), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()
    print(json.dumps({"phase": "task2_cicm_spread_done", "family": args.family,
                      "done": done}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path,
                    default=Path("runs/p14b/task2_spread/plan_private.json"))
    ap.add_argument("--out", type=Path,
                    default=Path("runs/p14b/task2_spread/cicm_spread_v1-maxnorm"))
    ap.add_argument("--family", choices=("qwen", "mistral"), required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    run(args)


if __name__ == "__main__":
    main()
