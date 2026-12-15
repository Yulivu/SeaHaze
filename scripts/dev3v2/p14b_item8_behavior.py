#!/usr/bin/env python3
"""Item 8: run none / CICM / ours on core3 using chained positions.

Correct chained old positions are handled by the same exact-template span
used for the given-position core3 table.  If the chain points old at another
message, that message has no matching recorded template; for those wrong
chains the old-action span is detected automatically inside the predicted
old message so the end-to-end condition remains runnable.  Never consult the
gold positions to choose the intervention target.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from scripts.dev3v2.p14b_core3 import MISTRAL, QWEN

CAL = {"qwen": "runs/p14b/s1v4/qwen/calibration/qwen",
       "mistral": "runs/p14b/s1v4/mistral/calibration/mistral"}


def cond_for(label, operation):
    if label == "none":
        return "none"
    if label == "CICM":
        return "CICM-extended-given"
    if label == "ours":
        return "old-zero-given" if operation == "revoke" else "v4-given"
    raise ValueError(f"unknown condition label {label}")


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def build_backend(model, family):
    from scripts import reset_mistral_tokenization, s26_detect38, s29_methods
    from scripts import reset_p13_backend as p13
    from scripts import s16_attention as s16
    from scripts.reset_noninterference_backend import NoninterferenceBackend
    from seahaze.reset.p7_action_span import action_token_span

    class ChainBackend(NoninterferenceBackend):
        def __init__(self, model_path, *, model_family):
            super().__init__(model_path, model_family=model_family)
            try:
                self.heads = [(layer, head) for layer in self.full_layers
                              for head in range(self.num_attention_heads)]
            except BaseException:
                self.close()
                raise

        def prepare(self, item):
            if self.model_family == "qwen":
                base = p13.p4.s17._prepare_messages(
                    self.tokenizer, item["messages"], target_index=None,
                    preserve_thinking=False)
            else:
                base = reset_mistral_tokenization.prepare_messages(
                    self.tokenizer, item["messages"], target_index=None,
                    preserve_thinking=False)
            if len(base["full_ids"]) + p13.MAX_NEW > s16.MAX_MODEL_LEN:
                raise ValueError("chained prompt exceeds generation context")
            target = item["positions"]["setting_message_index"]
            update = item["positions"]["update_message_index"]
            messages = item["messages"]
            if (not isinstance(target, int) or isinstance(target, bool)
                    or not isinstance(update, int) or isinstance(update, bool)
                    or not 0 <= target < update < len(messages) - 1
                    or messages[target]["role"] != "user"
                    or messages[update]["role"] != "user"):
                raise ValueError("invalid chained positions")
            self.item = item
            self.base = base
            self.logit_store = None
            self.auto_span = False
            try:
                action = action_token_span(item, base)
            except ValueError:
                span, _attention, _generated = s26_detect38._capture_auto_full(
                    self.model, self.tokenizer, base,
                    base["message_token_spans"][target], self.heads, max_new=8)
                low, high = map(int, span)
                message_start, message_end = base["message_token_spans"][target]
                if not message_start <= low < high <= message_end:
                    raise ValueError("automatic action span outside chained old message")
                action = (low, high)
                self.auto_span = True
            self.rule = {
                "rule_index": target, "update_index": update,
                "action": list(range(*action)),
                "msg": list(range(*base["message_token_spans"][target])),
                "update": list(range(*base["message_token_spans"][update])),
            }
            self.cache = p13.p4.s22_f_run.s21_core.read_prefix(
                self.model, base["prefix_ids"])

        def generate(self, condition):
            if condition != "old-zero-given":
                return super().generate(condition)
            import torch
            from scripts import s31_version
            from scripts.reset_p13_backend import MAX_NEW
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

    return ChainBackend(str(model), model_family=family)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--family", choices=("qwen", "mistral"), required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", default="CICM,ours",
                    help="comma list of none,CICM,ours")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    args = ap.parse_args()
    labels = [x.strip() for x in args.conditions.split(",") if x.strip()]
    items = json.loads(args.release.read_bytes())["items"]
    items.sort(key=lambda x: x["item_id"])
    out = args.out / args.family
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    model = QWEN if args.family == "qwen" else MISTRAL
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict

    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    done = 0
    try:
        backend = build_backend(model, args.family)
        try:
            for number, item in enumerate(items, 1):
                if args.shard_count > 1 and (number - 1) % args.shard_count != args.shard_index:
                    continue
                wanted = [cond_for(label, item["operation"]) for label in labels]
                need = [c for c in dict.fromkeys(wanted)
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
                            "item_id": item["item_id"], "model": args.family,
                            "condition": condition, "operation": item["operation"],
                            "reset_type": item["reset_type"], "r_count": item["r_count"],
                            "positions": item["positions"], "reply": reply,
                            "chained_link": item.get("chained_link"),
                            "auto_action_span": bool(getattr(backend, "auto_span", False)),
                            "gated": bool(score.gated_correct), "raw": bool(score.raw_correct),
                            "valid": bool(score.valid), "old_match": bool(score.old_match),
                            "new_match": bool(score.new_match),
                            "invalid_reason": score.invalid_reason,
                        }
                        dump(out / f'{item["item_id"]}__{condition}.json', row)
                finally:
                    backend.finish_item()
                done += 1
                if done % 2 == 0 or number == len(items):
                    print(json.dumps({"phase": "item8_behavior", "family": args.family,
                                      "done": done, "shard": args.shard_index}), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()


if __name__ == "__main__":
    main()
