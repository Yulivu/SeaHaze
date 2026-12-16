#!/usr/bin/env python3
"""Task 3 one-shot evaluation: attention conditions on new items.

Runs the four attention conditions for Qwen and Mistral on the same rows as
the prompt runner (2077 new changed + 1383 new-history keep probes):
  * cicm_top1   : CICM-extended head bias on the top-1 chain link;
  * cicm_spread : CICM-extended head bias summed over all valid chain
                  candidates, each beta multiplied by the v1-maxnorm weight
                  w_l = confidence_l / max(confidence);
  * ours_top1   : old-zero (revoke) / version substitution (revise) on top-1;
  * ours_spread : v1-maxnorm spread over all valid chain candidates.
No valid chain -> no model run; the report falls back to the exact ``none``
row, matching item-8/Task-2 intent-to-treat convention.  Gold positions are
never consulted when selecting intervention targets.  Never prints item,
question, or reply text; private rows stay under ``--out``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

from scripts.dev3v2.p14b_core3 import MISTRAL, QWEN
from scripts.dev3v2.p14b_expand_eval_common import (
    ATTENTION_CONDITIONS, TIERS, dump, load, load_eval_items, row_meta,
    score_reply_row, select_eval_items,
)


def build_backend(model, family):
    from scripts import reset_mistral_tokenization, s26_detect38, s29_methods, s31_version
    from scripts import reset_p13_backend as p13
    from scripts import s16_attention as s16
    from scripts.reset_noninterference_backend import NoninterferenceBackend
    from seahaze.reset.p7_action_span import action_token_span

    class ExpandEvalBackend(NoninterferenceBackend):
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

        def prepare_item(self, item, links):
            if self.model_family == "qwen":
                base = p13.p4.s17._prepare_messages(
                    self.tokenizer, item["messages"], target_index=None,
                    preserve_thinking=False)
            else:
                base = reset_mistral_tokenization.prepare_messages(
                    self.tokenizer, item["messages"], target_index=None,
                    preserve_thinking=False)
            if len(base["full_ids"]) + p13.MAX_NEW > s16.MAX_MODEL_LEN:
                raise ValueError("spread prompt exceeds generation context")
            if not links:
                raise ValueError("attention item has no valid candidates")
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
            self.top_idx = max(
                range(len(entries)),
                key=lambda j: (
                    float(entries[j].get("detector_prob") or 0.0),
                    float(entries[j]["confidence"]),
                    int(entries[j]["update"]),
                ))
            self.span_meta = [
                {k: e[k] for k in ("old", "update", "weight", "confidence",
                                   "detector_prob", "kind", "correct",
                                   "auto_action_span")}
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

        def _weighted_cicm_bias(self, selected, logit_store):
            import torch
            key_len = len(self.base["full_ids"])
            output = {
                layer: torch.zeros(
                    (self.num_attention_heads, key_len),
                    dtype=torch.float32, device="cuda:0")
                for layer in self.full_layers
            }
            for entry, weight in selected:
                w = min(1.0, max(0.0, float(weight)))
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

        def _generate_cicm(self, condition):
            logit_store = self._ensure_logit_store()
            if condition == "cicm_top1":
                selected = [(self.entries[self.top_idx], 1.0)]
            elif condition == "cicm_spread":
                selected = [(entry, entry["weight"]) for entry in self.entries]
            else:
                raise ValueError(condition)
            bias = self._weighted_cicm_bias(selected, logit_store)
            return s29_methods._decode_cicm(
                self.model, self.tokenizer, self.base, bias, self.eos,
                base_cache=self.cache, last_only=False)

        def _generate_ours(self, condition):
            import torch
            from scripts.reset_p13_backend import MAX_NEW
            if condition == "ours_top1":
                entries = [self.entries[self.top_idx]]
                weights = [1.0]
            elif condition == "ours_spread":
                entries = self.entries
                weights = [entry["weight"] for entry in self.entries]
            else:
                raise ValueError(condition)
            operation = self.item["operation"]
            mode = "old_zero" if operation == "revoke" else "version"
            version_links = []
            for entry, weight in zip(entries, weights, strict=True):
                link = s31_version.make_link(entry["rule"], math.exp(4))
                link["weight"] = float(weight)
                link["spread_mode"] = mode
                version_links.append(link)
            mask = s31_version.user_mask_for_prepared(self.base, device="cuda:0")
            original_version_sub = s31_version.version_sub

            def spread_old_zero(att, links_, r, g, user_mask=None):
                out = att.clone()
                old_groups = {}
                new_indices = []
                for link_ in links_:
                    w = min(1.0, max(0.0, float(link_.get("weight", 1.0))))
                    if w <= 0:
                        continue
                    old_list = [int(v) for v in link_["old"].tolist()]
                    key = tuple(old_list)
                    old_groups[key] = max(old_groups.get(key, 0.0), w)
                    new_indices.extend(int(v) for v in link_["new"].tolist())
                removed_cnt = 0
                for key, w in old_groups.items():
                    old_t = torch.tensor(list(key), dtype=torch.long, device=out.device)
                    a_old = out[..., old_t].sum(-1, keepdim=True)
                    out[..., old_t] = out[..., old_t] * (1.0 - w)
                    removed_cnt = removed_cnt + w * a_old
                rest = torch.ones(out.shape[-1], dtype=torch.bool, device=out.device)
                for key in old_groups:
                    rest[list(key)] = False
                if new_indices:
                    rest[torch.tensor(sorted(set(new_indices)), dtype=torch.long,
                                      device=out.device)] = False
                a_rest = out[..., rest].sum(-1, keepdim=True)
                desired_rest = a_rest + removed_cnt
                scale = desired_rest / a_rest.clamp_min(1e-30)
                scaled = out[..., rest] * scale
                out[..., rest] = torch.where(a_rest > 0, scaled, out[..., rest])
                return out

            def spread_version(att, links_, r, g, user_mask=None):
                out = att.clone()
                for link_ in links_:
                    w = min(1.0, max(0.0, float(link_.get("weight", 1.0))))
                    if w <= 0:
                        continue
                    single = original_version_sub(
                        out, [link_], r, g, user_mask=user_mask)
                    out = (1.0 - w) * out + w * single
                return out

            def spread_sub(att, links_, r, g, user_mask=None):
                if not links_:
                    return att
                if links_[0].get("spread_mode") == "old_zero":
                    return spread_old_zero(att, links_, r, g, user_mask=user_mask)
                return spread_version(att, links_, r, g, user_mask=user_mask)

            s31_version.version_sub = spread_sub
            try:
                return s31_version.generate_with_version(
                    self.model, self.tokenizer, self.cache, self.base,
                    version_links, g=16, max_new=MAX_NEW, eos=self.eos,
                    user_mask=mask,
                )
            finally:
                s31_version.version_sub = original_version_sub

        def generate_condition(self, condition):
            if condition in ("cicm_top1", "cicm_spread"):
                return self._generate_cicm(condition)
            if condition in ("ours_top1", "ours_spread"):
                return self._generate_ours(condition)
            raise ValueError(condition)

        def finish_item(self):
            super().finish_item()
            for name in ("entries", "span_meta", "auto_span", "top_idx"):
                if hasattr(self, name):
                    delattr(self, name)

    return ExpandEvalBackend(str(model), model_family=family)


def summarize(rows_by_cond, family, items):
    linked_ids = {it["item_id"] for it in items if it["top_link"] is not None}
    summary = {"stage": "expand_eval_attention_done", "family": family,
               "items": len(items), "linked_items": len(linked_ids),
               "no_chain_items": len(items) - len(linked_ids), "conditions": {}}
    for cond, rows in sorted(rows_by_cond.items()):
        groups = {}
        for row in rows.values():
            for key in ("all", f'{row.get("scope")}:{row.get("reset_type")}:{row.get("operation")}',
                        f'{row.get("scope")}:probe:{row.get("probe_kind")}'
                        if row.get("probe_kind") else None):
                if key is None:
                    continue
                bucket = groups.setdefault(key, {"n": 0, "pass": 0, "valid": 0})
                bucket["n"] += 1
                bucket["pass"] += int(bool(row.get("gated")))
                bucket["valid"] += int(bool(row.get("valid")))
        summary["conditions"][cond] = groups
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", type=Path,
                    default=Path("runs/p14b/expand/release_new_private.json"))
    ap.add_argument("--probes", type=Path,
                    default=Path("runs/p14b/expand/probes/keep_probes_private.json"))
    ap.add_argument("--details", type=Path,
                    default=Path("runs/p14b/expand/online_chain/details_private.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/expand/eval_new/attention"))
    ap.add_argument("--family", choices=("qwen", "mistral"), required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--conditions",
                    default="cicm_top1,cicm_spread,ours_top1,ours_spread")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--tier", choices=TIERS, default="all")
    args = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    for condition in conditions:
        if condition not in ATTENTION_CONDITIONS:
            raise ValueError(condition)
    items = load_eval_items(args.release, args.probes, args.details)
    items = select_eval_items(items, args.tier)
    items.sort(key=lambda x: x["item_id"])
    if args.shard_count > 1:
        items = [it for number, it in enumerate(items)
                 if number % args.shard_count == args.shard_index]
    if args.limit:
        items = items[:args.limit]
    linked = [it for it in items if it["top_link"] is not None]
    if args.validate_only:
        print(json.dumps({"stage": "expand_eval_attention_validate",
                          "family": args.family, "tier": args.tier,
                          "items": len(items), "linked_items": len(linked),
                          "no_chain_items": len(items) - len(linked),
                          "conditions": conditions}), flush=True)
        return
    out = args.out / args.family
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows_by_cond = {c: load(out / f"rows_{c}.json", {}) or {} for c in conditions}
    for c in conditions:
        if not isinstance(rows_by_cond[c], dict):
            rows_by_cond[c] = {}
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_p13_backend import MAX_NEW
    from scripts.reset_fresh_generate_stage import MemoryGuard

    pending = [it for it in linked
               if any(it["item_id"] not in rows_by_cond[c] for c in conditions)]
    print(json.dumps({"stage": "expand_eval_attention_start", "family": args.family,
                      "tier": args.tier, "items": len(items),
                      "linked_items": len(linked), "pending_items": len(pending),
                      "conditions": conditions}), flush=True)
    model = QWEN if args.family == "qwen" else MISTRAL
    guard = MemoryGuard(str(args.gpu))
    guard.thread.start()
    started = time.time()
    last_save = started
    done = 0
    timing_seconds = {"prepare": 0.0, "item_total": 0.0,
                      **{c: 0.0 for c in conditions}}
    try:
        ensure_gpu_headroom(str(args.gpu))
        backend = build_backend(model, args.family)
        ensure_gpu_headroom(str(args.gpu))
        try:
            for item in pending:
                need = [c for c in conditions if item["item_id"] not in rows_by_cond[c]]
                if not need:
                    continue
                ensure_gpu_headroom(str(args.gpu))
                item_started = time.time()
                backend.prepare_item(item, item["candidate_links"])
                timing_seconds["prepare"] += time.time() - item_started
                try:
                    for condition in need:
                        cond_started = time.time()
                        ids, reply = backend.generate_condition(condition)
                        timing_seconds[condition] += time.time() - cond_started
                        row = row_meta(item, args.family, condition)
                        row.update(score_reply_row(item, reply))
                        row.update({
                            "reply": reply,
                            "fallback_no_chain": False,
                            "position_source": "chain_candidates",
                            "n_candidates": len(backend.entries),
                            "candidate_meta": backend.span_meta,
                            "auto_action_span": bool(backend.auto_span),
                            "input_tokens": len(backend.base["full_ids"]),
                            "output_tokens": len(ids),
                            "max_new_tokens": MAX_NEW,
                            "truncated": bool(len(ids) >= MAX_NEW),
                            "native_tokens": True,
                            "chat_template_thinking": False,
                        })
                        rows_by_cond[condition][item["item_id"]] = row
                finally:
                    backend.finish_item()
                timing_seconds["item_total"] += time.time() - item_started
                done += 1
                now = time.time()
                if done % args.save_every == 0 or now - last_save >= 60:
                    for condition in conditions:
                        dump(out / f"rows_{condition}.json", rows_by_cond[condition])
                    last_save = now
                    print(json.dumps({"stage": "expand_eval_attention",
                                      "family": args.family, "tier": args.tier,
                                      "done": done, "total": len(pending),
                                      "elapsed_seconds": round(now - started, 1),
                                      "rows_per_min": round(
                                          done * len(conditions) * 60.0
                                          / max(now - started, 1e-9), 2),
                                      "timing_seconds": {
                                          k: round(v, 1)
                                          for k, v in timing_seconds.items()}}),
                          flush=True)
        finally:
            backend.close()
            for condition in conditions:
                dump(out / f"rows_{condition}.json", rows_by_cond[condition])
    finally:
        guard.stop.set()
    summary = summarize(rows_by_cond, args.family, items)
    dump(out / "summary.json", summary)
    print(json.dumps({"stage": "expand_eval_attention_done", "family": args.family,
                      "tier": args.tier, "items": len(items),
                      "linked_items": len(linked),
                      "rows": {c: len(rows_by_cond[c]) for c in conditions},
                      "pass": {c: sum(int(r.get("gated")) for r in rows_by_cond[c].values())
                               for c in conditions}}), flush=True)


if __name__ == "__main__":
    main()
