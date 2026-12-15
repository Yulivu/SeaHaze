#!/usr/bin/env python3
"""Queue item 3: Gemma-4-31B CICM and ours on the 150 content revoke items."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from scripts import reset_p13_positions, s16_attention as s16, s29_methods, s31_version
from scripts.reset_p13_backend import MAX_NEW, Backend
from seahaze.reset.p7_action_span import action_token_span
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

GEMMA = "/data/Research/models/gemma-4-31b-it/842da3794eaa0b77d5f08bae87a17459d91ff475"
CONTENT = {"T1", "T8"}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


class GemmaContentBackend(Backend):
    def __init__(self, model_path):
        super().__init__(model_path)
        try:
            self.num_attention_heads = int(self.structure["num_attention_heads"])
            self.full_layers = sorted(int(layer) for layer in s16.CTX["full_layers"])
            if self.num_attention_heads < 1 or not self.full_layers:
                raise ValueError("Gemma CICM requires valid attention heads and full layers")
            self.extended_heads = {
                layer: set(range(self.num_attention_heads)) for layer in self.full_layers
            }
            s29_methods.MAX_NEW = MAX_NEW
        except BaseException:
            self.close()
            raise

    def prepare(self, item):
        if item["operation"] not in {"revoke", "revise"}:
            raise ValueError("Gemma content backend requires a changed focus rule")
        self.item = item
        from scripts import reset_p4_main as p4
        self.base = p4.s17._prepare_messages(
            self.tokenizer, item["messages"], target_index=None, preserve_thinking=False
        )
        if len(self.base["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
            raise ValueError("Gemma prompt exceeds generation context")
        reset_p13_positions.given_spec(item, self.base, "SA-1")
        target = item["positions"]["setting_message_index"]
        update = item["positions"]["update_message_index"]
        action = action_token_span(item, self.base)
        self.rule = {
            "rule_index": target, "update_index": update,
            "action": list(range(*action)),
            "msg": list(range(*self.base["message_token_spans"][target])),
            "update": list(range(*self.base["message_token_spans"][update])),
        }
        from scripts import reset_p4_main as p4
        self.cache = p4.s22_f_run.s21_core.read_prefix(self.model, self.base["prefix_ids"])
        self.logit_store = None

    def generate(self, condition):
        if condition == "CICM-extended-given":
            if self.logit_store is None:
                spans = s29_methods._capture_spans(self.base, [self.rule])
                self.logit_store = s29_methods._capture_logit_store(
                    self.model, self.base, spans, prefix_cache=self.cache,
                )
            bias = s29_methods._cicm_bias(
                prepared=self.base, rules=[self.rule], logit_store=self.logit_store,
                multiplier=8, selected_heads=self.extended_heads,
                full_layers=self.full_layers, heads_per_layer=self.num_attention_heads,
            )
            return s29_methods._decode_cicm(
                self.model, self.tokenizer, self.base, bias, self.eos,
                base_cache=self.cache, last_only=False,
            )
        if condition == "old-zero-given":
            import torch
            link = s31_version.make_link(self.rule, math.exp(4))
            mask = s31_version.user_mask_for_prepared(self.base, device="cuda:0")
            original = s31_version.version_sub

            def old_zero_sub(att, links_, r, g, user_mask=None):
                out = att.clone()
                for link_ in links_:
                    old, new = link_["old"], link_["new"]
                    a_new = out[..., new].sum(-1, keepdim=True)
                    rest = torch.ones(out.shape[-1], dtype=torch.bool, device=out.device)
                    rest[old] = False
                    rest[new] = False
                    a_rest = out[..., rest].sum(-1, keepdim=True)
                    desired = (1.0 - a_new).clamp_min(0.0)
                    scale = desired / a_rest.clamp_min(1e-30)
                    scaled = out[..., rest] * scale
                    unchanged = out[..., rest]
                    out[..., rest] = torch.where(a_rest > 0, scaled, unchanged)
                    out[..., old] = 0.0
                return out

            s31_version.version_sub = old_zero_sub
            try:
                return s31_version.generate_with_version(
                    self.model, self.tokenizer, self.cache, self.base, [link],
                    g=16, max_new=MAX_NEW, eos=self.eos, user_mask=mask,
                )
            finally:
                s31_version.version_sub = original
        raise ValueError(f"unknown Gemma content condition {condition}")

    def finish_item(self):
        if hasattr(self, "logit_store"):
            del self.logit_store
        super().finish_item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--conditions", default="CICM-extended-given,old-zero-given")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke-first", action="store_true")
    args = ap.parse_args()
    if os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("set RESET_ALLOW_LOCAL_MODEL=1")
    items_by_id = {}
    for release_path in args.release:
        release = json.loads(release_path.read_bytes())
        for item in release["items"]:
            if item["operation"] == "revoke" and item["reset_type"] in CONTENT:
                items_by_id[item["item_id"]] = item
    items = sorted(items_by_id.values(), key=lambda x: x["item_id"])
    if args.limit:
        items = items[:args.limit]
    conditions = tuple(args.conditions.split(","))
    out = args.out / "gemma"
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom

    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    try:
        backend = GemmaContentBackend(GEMMA)
        try:
            for number, item in enumerate(items, 1):
                need = [c for c in conditions
                        if not (out / f'{item["item_id"]}__{c}.json').exists()]
                if not need:
                    continue
                ensure_gpu_headroom(args.gpu)
                backend.prepare(item)
                try:
                    for condition in need:
                        _, reply = backend.generate(condition)
                        score = score_reply(reply, setting_spec_from_dict(item["setting"]))
                        row = {
                            "item_id": item["item_id"], "model": "gemma",
                            "condition": condition, "r_count": item["r_count"],
                            "operation": item["operation"], "reset_type": item["reset_type"],
                            "reply": reply, "gated": bool(score.gated_correct),
                            "raw": bool(score.raw_correct), "valid": bool(score.valid),
                            "old_match": bool(score.old_match),
                            "new_match": bool(score.new_match),
                            "invalid_reason": score.invalid_reason,
                        }
                        dump(out / f'{item["item_id"]}__{condition}.json', row)
                finally:
                    backend.finish_item()
                if number % 1 == 0:
                    print(json.dumps({"phase": "gemma_content", "done": number,
                                      "total": len(items)}), flush=True)
                if args.smoke_first and number == 1:
                    break
        finally:
            backend.close()
    finally:
        guard.stop.set()
    summary = {}
    for path in sorted(out.glob("*.json")):
        if path.name == "summary.json":
            continue
        row = json.loads(path.read_bytes())
        key = f'{row["condition"]}:{row["reset_type"]}:R{row["r_count"]}'
        bucket = summary.setdefault(key, {"n": 0, "pass": 0, "invalid": 0})
        bucket["n"] += 1
        bucket["pass"] += int(row["gated"])
        bucket["invalid"] += int(not row["valid"])
    dump(out / "summary.json", {"stage": "gemma_content", "conditions": list(conditions),
                                "groups": summary})
    print(json.dumps({"phase": "gemma_content_done", "groups": summary}), flush=True)


if __name__ == "__main__":
    main()
