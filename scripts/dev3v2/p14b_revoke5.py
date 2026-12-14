#!/usr/bin/env python3
"""P14b section 1: five-column revoke-version comparison on GPU1.

Columns:
  1 v4        -- version substitution, ratio exp(4), g=16, user-mask kept
  2 vs_inf    -- version substitution, ratio infinity (all old action -> update), g=16
  3 old_zero  -- lower old action only; update/revoke message is not raised
  4 vsteer    -- V-Steer given action/update spans (independent calibration)
  5 delete_old-- internal comparison: delete old-instruction sentence + its ack

Items: the 28 reissued (v2) revoke items.  Item 479 is generated but excluded
from all scoring and from the selection tally.  One run per model family.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from scripts import reset_mistral_tokenization, reset_p13_decode, s12_vsteer, s31_version
from scripts import reset_p4_main as p4
from scripts import s16_attention as s16
from scripts.reset_dev3_given_backend import synthetic_calibration
from scripts.reset_noninterference_backend import NoninterferenceBackend
from scripts.reset_p13_backend import MAX_NEW
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict
from seahaze.reset.private_checkpoints import Checkpoints, _publish, digest

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ("v4", "vs_inf", "old_zero", "vsteer", "delete_old")
SELECTION_COLUMNS = ("v4", "vs_inf", "old_zero")
EXCLUDED = ("|479|",)


def excluded(item):
    return any(marker in str(item.get("item_id", "")) or marker in str(item.get("base_id", ""))
               for marker in EXCLUDED)


class Revoke5Backend(NoninterferenceBackend):
    def __init__(self, model_path, *, model_family, calibration_dir):
        super().__init__(model_path, model_family=model_family)
        try:
            out = Path(calibration_dir) / model_family
            out.mkdir(parents=True, exist_ok=True)
            selection = s12_vsteer._discover_heads(
                self.model, self.tokenizer, self.structure, synthetic_calibration(), out, "value",
            )
            self.selected_heads = s12_vsteer._selected_heads(
                selection["stats_private"],
                n_q=int(self.structure["num_attention_heads"]),
                n_kv=int(self.structure["num_key_value_heads"]),
            )
            if not self.selected_heads:
                raise ValueError("V-Steer calibration selected no heads")
        except BaseException:
            self.close()
            raise

    def _run_sub(self, links, g, *, old_zero=False, vs_inf=False):
        import torch

        mask = s31_version.user_mask_for_prepared(self.base, device="cuda:0")
        record = {}
        original = None
        if vs_inf:
            original = s31_version.version_sub

            def vs_inf_sub(att, links_, r, g, user_mask=None):
                out = att.clone()
                if user_mask is not None:
                    user_mask = torch.as_tensor(user_mask, dtype=torch.bool, device=att.device)
                    if not bool(user_mask.any().item()):
                        user_mask = None
                for link in links_:
                    old, new = link["old"], link["new"]
                    a_old = out[..., old].sum(-1, keepdim=True)
                    a_new = out[..., new].sum(-1, keepdim=True)
                    total = a_old + a_new
                    violated = a_old > 0
                    scaled = total if g == 1 else g * total / (1 + (g - 1) * total)
                    if user_mask is None:
                        untouched = out * ((1 - scaled) / (1 - total).clamp_min(1e-30))
                    else:
                        rest = ~user_mask
                        rest[old] = False
                        rest[new] = False
                        a_rest = out[..., rest].sum(-1, keepdim=True)
                        extra = (scaled - total).clamp_min(0)
                        taken = torch.minimum(extra, 0.9 * a_rest)
                        scaled = total + taken
                        rest_scale = (a_rest - taken) / a_rest.clamp_min(1e-30)
                        untouched = out.clone()
                        untouched[..., rest] = out[..., rest] * rest_scale
                    new_share = scaled
                    old_share = scaled - scaled
                    untouched[..., new] = out[..., new] * (
                        new_share / a_new.clamp_min(1e-30)
                    )
                    untouched[..., old] = out[..., old] * (
                        old_share / a_old.clamp_min(1e-30)
                    )
                    out = torch.where(violated, untouched, out)
                return out

            s31_version.version_sub = vs_inf_sub
        if old_zero:
            original = s31_version.version_sub

            def old_zero_sub(att, links_, r, g, user_mask=None):
                out = att.clone()
                for link in links_:
                    old, new = link["old"], link["new"]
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
            ids, reply = s31_version.generate_with_version(
                self.model, self.tokenizer, self.cache, self.base, links,
                g=g, max_new=MAX_NEW, eos=self.eos, record=record,
                user_mask=mask, record_user_mask=mask,
            )
        finally:
            if original is not None:
                s31_version.version_sub = original
        return ids, reply, summarize_record(record)

    def generate_column(self, column):
        if column == "v4":
            link = s31_version.make_link(self.rule, math.exp(4))
            ids, reply, masses = self._run_sub([link], 16)
            return ids, reply, {"masses": masses, "ratio": math.exp(4), "g": 16}
        if column == "vs_inf":
            link = s31_version.make_link(self.rule, math.inf)
            ids, reply, masses = self._run_sub([link], 16, vs_inf=True)
            return ids, reply, {"masses": masses, "ratio": "inf", "g": 16}
        if column == "old_zero":
            link = s31_version.make_link(self.rule, math.exp(4))
            ids, reply, masses = self._run_sub([link], 16, old_zero=True)
            return ids, reply, {"masses": masses, "variant": "lower_old_only"}
        if column == "vsteer":
            update, action = self.rule["update"], self.rule["action"]
            length = len(self.base["full_ids"])
            a_mask = s12_vsteer._span_mask(length, update[0], update[-1] + 1)
            b_mask = s12_vsteer._span_mask(length, action[0], action[-1] + 1)
            ids, reply = s12_vsteer._vsteer_generate(
                self.model, self.tokenizer, self.base, self.selected_heads,
                a_mask, b_mask, self.eos, MAX_NEW,
            )
            return ids, reply, {"variant": "vsteer_given_action"}
        if column == "delete_old":
            index = int(self.item["positions"]["setting_message_index"])
            messages = self.item["messages"]
            if (not 0 <= index < len(messages) - 1
                    or messages[index].get("role") != "user"
                    or messages[index + 1].get("role") != "assistant"):
                raise ValueError("old instruction sentence is not a user/assistant pair")
            removed = messages[index:index + 2]
            modified = messages[:index] + messages[index + 2:]
            if self.model_family == "mistral":
                prepared = reset_mistral_tokenization.prepare_messages(
                    self.tokenizer, modified, target_index=None, preserve_thinking=False,
                )
            else:
                prepared = p4.s17._prepare_messages(
                    self.tokenizer, modified, target_index=None, preserve_thinking=False,
                )
            if len(prepared["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
                raise ValueError("delete-old prompt exceeds generation context")
            cache = p4.s22_f_run.s21_core.read_prefix(self.model, prepared["prefix_ids"])
            ids, reply = reset_p13_decode.generate(
                self.model, self.tokenizer, prepared, cache, self.eos, max_new=MAX_NEW,
            )
            return ids, reply, {"removed_indices": [index, index + 1],
                                "removed_messages": removed}
        raise ValueError(f"unknown column {column}")


def summarize_record(record):
    if not record:
        return {}
    out = {}
    for key in ("old_before", "new_before", "other_before", "old_after", "new_after",
                "other_after", "user_before", "user_after", "rest_before", "rest_after"):
        values = [value for layer in record.values() for value in layer.get(key, [])]
        if values:
            out[f"{key}_mean"] = sum(values) / len(values)
    out["layers"] = len(record)
    return out


def load_items(args):
    release = json.loads(args.release.read_bytes())
    if release.get("version") != "dev3-reissued-v2":
        raise ValueError("published dev3-reissued-v2 input required")
    mapping_ids = {row["item_id"] for row in release["mapping"]}
    if len(mapping_ids) != 44:
        raise ValueError("reissued mapping incomplete")
    items = [item for item in release["items"]
             if item["item_id"] in mapping_ids and item["operation"] == "revoke"]
    if len(items) != 28:
        raise ValueError(f"expected 28 reissued revoke items, got {len(items)}")
    if any(item["item_id"] not in mapping_ids for item in items):
        raise ValueError("revoke item outside reissued mapping")
    if len({item["item_id"] for item in items}) != 28:
        raise ValueError("duplicate reissued revoke item")
    return items


def key(item_id, column):
    return digest([item_id, column])


def keys(items):
    return [key(item["item_id"], column) for item in items for column in COLUMNS]


def identity(args, items, family, revision):
    scripts = sorted((ROOT / "scripts").glob("reset_*.py")) + sorted((ROOT / "scripts").glob("s*.py"))
    sources = scripts + sorted((ROOT / "src/seahaze/reset").glob("*.py"))
    from scripts.reset_list_judge_selfcheck import file_hash, model_files

    return {
        "stage": "p14b_revoke5",
        "release_sha256": file_hash(args.release),
        "items_sha256": digest(items),
        "columns": list(COLUMNS),
        "decode": "greedy_full_256",
        "source_files": {str(path.relative_to(ROOT)): file_hash(path) for path in sources},
        "script_sha256": file_hash(Path(__file__).resolve()),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "model_family": family,
        "revision_claimed": revision,
        "model_files": model_files(args.model, immutable_cache=args.immutable_model_cache),
        "gpu": args.gpu,
    }


def score_row(item, entry):
    score = score_reply(entry["reply"], setting_spec_from_dict(item["setting"]))
    return {
        "gated": bool(score.gated_correct),
        "raw": bool(score.raw_correct),
        "valid": bool(score.valid),
        "old_match": bool(score.old_match),
        "new_match": bool(score.new_match),
        "invalid_reason": score.invalid_reason,
    }


def summarize(items, rows, family):
    by_column = {column: {"pass": 0, "raw": 0, "valid": 0, "invalid": 0, "n": 0}
                 for column in COLUMNS}
    by_reset = defaultdict(lambda: {column: {"pass": 0, "n": 0} for column in COLUMNS})
    by_r = defaultdict(lambda: {column: {"pass": 0, "n": 0} for column in COLUMNS})
    detail = []
    scored = [item for item in items if not excluded(item)]
    for item in scored:
        columns_out = {}
        for column in COLUMNS:
            entry = rows[key(item["item_id"], column)]
            score = score_row(item, entry)
            columns_out[column] = score
            bucket = by_column[column]
            bucket["n"] += 1
            bucket["pass"] += int(score["gated"])
            bucket["raw"] += int(score["raw"])
            bucket["valid"] += int(score["valid"])
            bucket["invalid"] += int(not score["valid"])
            rt = str(item["setting"].get("reset_type"))
            by_reset[rt][column]["n"] += 1
            by_reset[rt][column]["pass"] += int(score["gated"])
            rkey = f'R{item["r_count"]}'
            by_r[rkey][column]["n"] += 1
            by_r[rkey][column]["pass"] += int(score["gated"])
        detail.append({
            "item_id": item["item_id"],
            "base_id": item.get("base_id"),
            "r_count": item.get("r_count"),
            "reset_type": item["setting"].get("reset_type"),
            "columns": columns_out,
        })
    excluded_items = [{
        "item_id": item["item_id"],
        "base_id": item.get("base_id"),
        "reason": "excluded from scoring by P14b",
        "columns": {column: score_row(item, rows[key(item["item_id"], column)])
                    for column in COLUMNS},
    } for item in items if excluded(item)]
    return {
        "mode": "p14b_revoke5",
        "family": family,
        "columns": list(COLUMNS),
        "selection_columns": list(SELECTION_COLUMNS),
        "n_total": len(items),
        "n_scored": len(scored),
        "excluded": excluded_items,
        "by_column": by_column,
        "by_reset_type": {k: dict(v) for k, v in sorted(by_reset.items())},
        "by_r": {k: dict(v) for k, v in sorted(by_r.items())},
        "details": detail,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--family", choices=("qwen", "mistral"), required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--immutable-model-cache", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+", args.gpu) or not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("invalid GPU or revision")
    items = load_items(args)
    if not args.execute:
        print(json.dumps({"stage": "p14b_revoke5_plan", "items": len(items),
                          "excluded": [item["item_id"] for item in items if excluded(item)],
                          "columns": list(COLUMNS),
                          "rows": len(items) * len(COLUMNS), "loads_model": False}))
        return
    if (os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1"
            or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
            or os.environ.get("HF_HUB_OFFLINE") != "1"
            or os.environ.get("TRANSFORMERS_OFFLINE") != "1"
            or os.getpid() != os.getpgrp() or os.getpid() != os.getsid(0)):
        raise RuntimeError("execute requires an authorized isolated GPU session and offline model loading")
    os.umask(0o077)
    if args.family == "mistral":
        from scripts import s17_target_interventions

        s17_target_interventions._prepare_messages = reset_mistral_tokenization.prepare_messages
    provenance = identity(args, items, args.family, args.revision)
    with Checkpoints(args.run, provenance, keys(items)) as store:
        rows = store.load()
        remaining = [item for item in items
                     if any(key(item["item_id"], column) not in rows for column in COLUMNS)]
        print(json.dumps({"stage": "p14b_revoke5_start", "family": args.family,
                          "items": len(items), "done": len(rows),
                          "remaining_items": len(remaining)}), flush=True)
        if remaining:
            import pynvml
            import torch

            from scripts.reset_active_rejudge import ExternalUseGuard
            from scripts.reset_fresh_generate_stage import MemoryGuard
            from scripts.reset_p7_eight_main import memory_fraction, valid_output
            from scripts.reset_p11_a_dev import ensure_gpu_headroom

            guard, sharing = MemoryGuard(args.gpu), ExternalUseGuard(args.gpu, pynvml)
            if not sharing.safe():
                raise RuntimeError("another process is using this GPU")
            torch.cuda.set_per_process_memory_fraction(memory_fraction(args.gpu), 0)
            guard.thread.start()
            sharing.thread.start()
            try:
                backend = Revoke5Backend(args.model, model_family=args.family,
                                         calibration_dir=args.run / "calibration")
                try:
                    for number, item in enumerate(remaining, 1):
                        ensure_gpu_headroom(args.gpu)
                        backend.prepare(item)
                        try:
                            for column in COLUMNS:
                                k = key(item["item_id"], column)
                                if k in rows:
                                    continue
                                ids, reply, meta = backend.generate_column(column)
                                valid_output(ids, reply)
                                entry = {
                                    "item_id": item["item_id"],
                                    "column": column,
                                    "output_ids": ids,
                                    "reply": reply,
                                    "metadata": {
                                        **meta,
                                        "positions": item["positions"],
                                        "reset_type": item["setting"].get("reset_type"),
                                        "r_count": item.get("r_count"),
                                    },
                                }
                                store.save(k, entry)
                                rows[k] = entry
                        finally:
                            backend.finish_item()
                        print(json.dumps({"stage": "p14b_revoke5_item", "family": args.family,
                                          "done": number, "total": len(remaining),
                                          "item_id": item["item_id"]}), flush=True)
                finally:
                    backend.close()
            finally:
                guard.stop.set()
                sharing.done.set()
        rows = store.load()
        if len(rows) != len(items) * len(COLUMNS):
            raise ValueError("incomplete revoke5 coverage")
        report = summarize(items, rows, args.family)
        store.save_report(report)
        detail_path = Path(args.run) / "detail.json"
        if not detail_path.exists():
            _publish(detail_path, report["details"])
        print(json.dumps({"stage": "p14b_revoke5_done", "family": args.family,
                          "by_column": report["by_column"]}, sort_keys=True))


if __name__ == "__main__":
    main()
