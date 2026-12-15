#!/usr/bin/env python3
"""Task 2: confidence-spread multi-candidate intervention on dev3+core3.

Intervention uses every online-chain candidate link (old, update) whose
detector/locator thresholds fired.  Each candidate gets confidence weight
``w_l = confidence_l / max(confidence)`` by default, so the highest-confidence
candidate keeps full intervention strength and lower-confidence candidates are
spread in proportionally.  For revoke items the intervention removes the
weighted fraction of attention on every candidate old-action span and
redistributes the removed mass proportionally to all non-old/non-new tokens
(with one link and weight 1 this is exactly old-zero-given).  For revise items
it applies confidence-weighted version substitution (one link weight 1 is
exactly v4-given).  No gold positions are consulted when choosing targets;
``correct`` in metadata is only carried for post-hoc reporting.

Modes:
  prepare : build private plan (dev3 changed + core3 changed + core3 keep probes)
            and a dev3 top-1 chained release for running same-scope CICM.
  run     : run one family/shard of the spread intervention.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

CONTENT_TYPES = {"T1", "T8"}
CAL = {"qwen": "runs/p14b/s1v4/qwen/calibration/qwen",
       "mistral": "runs/p14b/s1v4/mistral/calibration/mistral"}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def valid_links(item, links):
    probe = item["positions"]["probe_message_index"]
    msgs = item["messages"]
    out = []
    for link in links or []:
        old, update = link.get("old"), link.get("update")
        if (not isinstance(old, int) or isinstance(old, bool)
                or not isinstance(update, int) or isinstance(update, bool)
                or not 0 <= old < update < probe
                or msgs[old].get("role") != "user"
                or msgs[update].get("role") != "user"):
            continue
        out.append(dict(link))
    return out


def top_link(links):
    return max(links, key=lambda l: (
        float(l.get("detector_prob", 0.0)), float(l.get("confidence", 0.0)),
        int(l["update"]))) if links else None


def prepare(args):
    dev_release = json.loads(args.dev_release.read_bytes())
    core_release = json.loads(args.core_release.read_bytes())
    keep_release = json.loads(args.keep.read_bytes())
    predictions = json.loads(args.predictions.read_bytes())
    details = json.loads(args.details.read_bytes())

    dev_changed = {i["item_id"]: i for i in dev_release["items"]
                   if i["operation"] in ("revoke", "revise")}
    core_changed = {i["item_id"]: i for i in core_release["items"]
                    if i["operation"] in ("revoke", "revise")}
    keep_items = {i["item_id"]: i for i in keep_release["items"]}
    detail_by_id = {}
    for record in details:
        if record.get("subset") in ("core3", "keep_probe"):
            detail_by_id[record["item_id"]] = record

    plan_items = []
    skipped = Counter()
    # dev3 changed items
    for iid, item in sorted(dev_changed.items()):
        pred = predictions.get(iid)
        raw_links = (pred or {}).get("links") or []
        links = valid_links(item, raw_links)
        if len(links) != len(raw_links):
            skipped["dev3_invalid_link"] += len(raw_links) - len(links)
        if not links:
            skipped["dev3_no_link"] += 1
            continue
        plan_items.append({"dataset": "dev3", "subset": "changed", "item": item,
                           "candidate_links": links})
    # core3 changed + keep probes
    for dataset_items, subset in ((core_changed, "changed"), (keep_items, "keep_probe")):
        for iid, item in sorted(dataset_items.items()):
            record = detail_by_id.get(iid)
            raw_links = (record or {}).get("links") or []
            links = valid_links(item, raw_links)
            if len(links) != len(raw_links):
                skipped[f"{subset}_invalid_link"] += len(raw_links) - len(links)
            if not links:
                skipped[f"{subset}_no_link"] += 1
                continue
            plan_items.append({"dataset": "core3", "subset": subset, "item": item,
                               "candidate_links": links})

    out = args.out
    dump(out / "plan_private.json", {
        "version": "p14b-task2-spread-plan-v1",
        "items": plan_items,
        "counts": {
            "items": len(plan_items),
            "by_dataset_subset": dict(sorted(Counter(
                f'{x["dataset"]}:{x["subset"]}' for x in plan_items).items())),
            "by_operation": dict(sorted(Counter(
                x["item"]["operation"] for x in plan_items).items())),
            "candidate_link_counts": dict(sorted(Counter(
                (len(x["candidate_links"])) for x in plan_items).items())),
            "skipped_no_or_invalid": dict(skipped),
        },
    })

    # Dev3 top-1 chained release for same-scope CICM (same format as item-8 release)
    derived_items = []
    dev_skipped = Counter()
    for iid, item in sorted(dev_changed.items()):
        pred = predictions.get(iid)
        links = valid_links(item, (pred or {}).get("links") or [])
        if not links:
            continue
        link = top_link(links)
        derived = copy.deepcopy(item)
        derived["positions"] = {
            **derived["positions"],
            "setting_message_index": link["old"],
            "update_message_index": link["update"],
        }
        derived["candidate_links"] = links
        derived["chained_link"] = {
            "setting_message_index": link["old"],
            "update_message_index": link["update"],
            "old_index": link["old"], "update_index": link["update"],
            "detector_prob": link.get("detector_prob"),
            "confidence": link.get("confidence"),
        }
        derived_items.append(derived)
    dump(out / "dev3_chained_release_private.json", {
        "version": "p14b-task2-dev3-chained-release",
        "items": derived_items,
    })
    dump(out / "prepare_summary.json", {
        "stage": "task2_prepare",
        "plan_items": len(plan_items),
        "dev3_chained_items": len(derived_items),
        "dev3_changed_items": len(dev_changed),
        "core3_changed_items": len(core_changed),
        "keep_probe_items": len(keep_items),
        "by_dataset_subset": dict(sorted(Counter(
            f'{x["dataset"]}:{x["subset"]}' for x in plan_items).items())),
        "by_dataset_subset_op": dict(sorted(Counter(
            f'{x["dataset"]}:{x["subset"]}:{x["item"]["operation"]}'
            for x in plan_items).items())),
        "content_revoke_linked": sum(
            1 for x in plan_items if x["subset"] == "changed"
            and x["item"]["operation"] == "revoke"
            and x["item"]["reset_type"] in CONTENT_TYPES),
        "skipped": dict(skipped),
    })
    print(json.dumps(load(out / "prepare_summary.json"), ensure_ascii=False), flush=True)


def build_backend(model, family, weighting):
    from scripts import reset_mistral_tokenization, s26_detect38, s31_version
    from scripts import reset_p13_backend as p13
    from scripts import s16_attention as s16
    from scripts.reset_noninterference_backend import NoninterferenceBackend
    from seahaze.reset.p7_action_span import action_token_span

    original_version_sub = s31_version.version_sub

    class SpreadBackend(NoninterferenceBackend):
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
                raise ValueError("spread prompt exceeds generation context")
            self.item = item
            self.base = base
            links = valid_links(item, item.get("candidate_links") or [])
            if not links:
                raise ValueError("spread item has no valid candidates")
            confs = [float(l.get("confidence", 0.0)) for l in links]
            if weighting == "maxnorm":
                denom = max(confs) if max(confs) > 0 else 1.0
                weights = [c / denom for c in confs]
            elif weighting == "sum":
                denom = sum(confs) if sum(confs) > 0 else 1.0
                weights = [c / denom for c in confs]
            elif weighting == "hard":
                weights = [1.0 for _ in links]
            elif weighting == "top1":
                top_idx = max(range(len(links)), key=lambda i: (
                    float(links[i].get("detector_prob", 0.0)), confs[i], links[i]["update"]))
                weights = [1.0 if i == top_idx else 0.0 for i in range(len(links))]
            else:
                raise ValueError(f"unknown weighting {weighting}")
            ordered = sorted(range(len(links)), key=lambda i: -weights[i])
            span_cache = {}
            self.rules = []
            span_meta = []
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
                self.rules.append({
                    "rule": rule, "weight": float(weights[i]),
                    "confidence": confs[i],
                    "detector_prob": link.get("detector_prob"),
                    "old": old, "update": update,
                })
                span_meta.append({
                    "old": old, "update": update, "weight": float(weights[i]),
                    "confidence": confs[i], "detector_prob": link.get("detector_prob"),
                    "kind": link.get("kind"), "correct": link.get("correct"),
                    "auto_action_span": bool(auto), "action_span": list(span),
                })
            self.span_meta = span_meta
            self.auto_span = any(m["auto_action_span"] for m in span_meta)
            self.cache = p13.p4.s22_f_run.s21_core.read_prefix(self.model, base["prefix_ids"])

        def generate(self, condition):
            if condition != "spread":
                raise ValueError("spread runner only generates spread condition")
            import torch
            from scripts.reset_p13_backend import MAX_NEW
            operation = self.item["operation"]
            mode = "old_zero" if operation == "revoke" else "version"
            version_links = []
            for entry in self.rules:
                link = s31_version.make_link(entry["rule"], math.exp(4))
                link["weight"] = entry["weight"]
                link["spread_mode"] = mode
                version_links.append(link)
            mask = s31_version.user_mask_for_prepared(self.base, device="cuda:0")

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
                    single = original_version_sub(out, [link_], r, g, user_mask=user_mask)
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
                    self.model, self.tokenizer, self.cache, self.base, version_links,
                    g=16, max_new=MAX_NEW, eos=self.eos, user_mask=mask,
                )
            finally:
                s31_version.version_sub = original_version_sub

    return SpreadBackend(str(model), model_family=family)


def probe_spec(item):
    from seahaze.reset.evaluation import setting_spec_from_dict
    pm = item["probe"]
    return setting_spec_from_dict({
        "setting_id": pm["sibling_setting_id"],
        "reset_type": pm["sibling_reset_type"],
        "operation": pm["kind"],
        "ambiguity": "L0",
        "check_kind": pm["check_kind"],
        "old_value": pm["old_value"],
        "new_value": None,
        "probe": pm["probe"],
    })


def run(args):
    from scripts.dev3v2.p14b_core3 import MISTRAL, QWEN
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict

    plan = json.loads(args.plan.read_bytes())
    items = sorted(plan["items"], key=lambda x: x["item"]["item_id"])
    model = QWEN if args.family == "qwen" else MISTRAL
    out = args.out / args.variant / args.family
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    done = 0
    try:
        backend = build_backend(model, args.family, args.weighting)
        try:
            for number, entry in enumerate(items, 1):
                if args.shard_count > 1 and (number - 1) % args.shard_count != args.shard_index:
                    continue
                if args.limit and done >= args.limit:
                    break
                item = copy.deepcopy(entry["item"])
                item["candidate_links"] = entry["candidate_links"]
                row_path = out / f'{item["item_id"]}.json'
                if row_path.exists():
                    continue
                ensure_gpu_headroom(args.gpu)
                backend.prepare(item)
                try:
                    _, reply = backend.generate("spread")
                    if entry["subset"] == "keep_probe":
                        score = score_reply(reply, probe_spec(item))
                        pm = item["probe"]
                        row = {
                            "item_id": item["item_id"],
                            "source_item_id": pm["source_item_id"],
                            "dataset": entry["dataset"], "subset": entry["subset"],
                            "model": args.family, "condition": "spread",
                            "variant": args.variant, "weighting": args.weighting,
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
                            "item_id": item["item_id"],
                            "dataset": entry["dataset"], "subset": entry["subset"],
                            "model": args.family, "condition": "spread",
                            "variant": args.variant, "weighting": args.weighting,
                            "operation": item["operation"],
                            "reset_type": item["reset_type"],
                            "r_count": item["r_count"],
                            "positions": item["positions"],
                        }
                    row.update({
                        "candidate_spans": backend.span_meta,
                        "n_candidates": len(backend.span_meta),
                        "auto_action_span": bool(backend.auto_span),
                        "reply": reply,
                        "gated": bool(score.gated_correct), "raw": bool(score.raw_correct),
                        "valid": bool(score.valid), "old_match": bool(score.old_match),
                        "new_match": bool(score.new_match),
                        "invalid_reason": score.invalid_reason,
                    })
                    dump(row_path, row)
                finally:
                    backend.finish_item()
                done += 1
                if done % 2 == 0:
                    print(json.dumps({"phase": "task2_spread", "family": args.family,
                                      "variant": args.variant, "shard": args.shard_index,
                                      "done": done, "weighting": args.weighting}), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()
    print(json.dumps({"phase": "task2_spread_done", "family": args.family,
                      "variant": args.variant, "shard": args.shard_index,
                      "done": done}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--dev-release", type=Path,
                   default=Path("runs/dev3_reissue_v2/kind-only-v14/reissue/dev3-reissued-v2.json"))
    p.add_argument("--predictions", type=Path, default=Path("runs/p14b/s3/predictions.json"))
    p.add_argument("--core-release", type=Path,
                   default=Path("runs/p14b/core3/scale1/release_private.json"))
    p.add_argument("--keep", type=Path,
                   default=Path("runs/p14b/probes/core3/keep_probes_private.json"))
    p.add_argument("--details", type=Path,
                   default=Path("runs/p14b/online_chain/core3/details_private.json"))
    p.add_argument("--out", type=Path, default=Path("runs/p14b/task2_spread"))
    p.set_defaults(func=prepare)

    r = sub.add_parser("run")
    r.add_argument("--plan", type=Path, default=Path("runs/p14b/task2_spread/plan_private.json"))
    r.add_argument("--family", choices=("qwen", "mistral"), required=True)
    r.add_argument("--gpu", default="0")
    r.add_argument("--out", type=Path, default=Path("runs/p14b/task2_spread"))
    r.add_argument("--variant", default="v1-maxnorm")
    r.add_argument("--weighting", choices=("maxnorm", "sum", "hard", "top1"),
                   default="maxnorm")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--shard-index", type=int, default=0)
    r.add_argument("--shard-count", type=int, default=1)
    r.set_defaults(func=run)

    args = ap.parse_args()
    if args.cmd == "run":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    args.func(args)


if __name__ == "__main__":
    main()
