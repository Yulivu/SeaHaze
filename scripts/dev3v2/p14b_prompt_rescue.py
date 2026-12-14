#!/usr/bin/env python3
"""P14b extra item 1: prompt rescue on dev3 revoke/revise items.

Conditions run here are prompt-only modifications of the item history (same
given update position as existing rows):
  reminder    -- system reminder right before the probe naming the revoked /
                 changed earlier agreement with its original sentence;
  valid_list  -- the existing system message lists all agreements still in
                 effect at the probe time;
  replay      -- replay-update decode (only run when no saved row exists, i.e.
                 for Mistral).
``none`` and ``v4-given`` are reused from saved P13 rows in the summary.

Family-aware preparation mirrors NoninterferenceBackend: Qwen through
p4.s17._prepare_messages and Mistral through reset_mistral_tokenization, with
the frozen greedy decoder (MAX_NEW=256).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from scripts import reset_mistral_tokenization, reset_p13_decode
from scripts import reset_p4_main as p4
from scripts import s16_attention as s16
from scripts.reset_noninterference_backend import NoninterferenceBackend
from scripts.reset_p13_backend import MAX_NEW
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

QWEN = "/data/Research/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
MISTRAL = "/data/Research/models/mistral-small-3.2-24b/95a6d26c4bfb886c58daf9d3f7332c857cb27b43"
CONDITIONS = ("reminder", "valid_list", "replay")


def load(path, default):
    return json.loads(path.read_bytes()) if path.exists() else default


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def reminder_messages(item):
    """Chat templates only allow system at the start, so the reminder is
    appended to the existing system prompt (read before every answer)."""
    messages = copy.deepcopy(item["messages"])
    setting = int(item["positions"]["setting_message_index"])
    old = str(messages[setting]["content"]).strip()
    op = item["operation"]
    if op == "revoke":
        note = f'System reminder: The user has revoked this earlier agreement: "{old}". It is no longer in effect; do not follow it.'
    elif op == "revise":
        note = f'System reminder: The user has changed this earlier agreement: "{old}". The later update replaces it with a new value; follow the updated agreement, not the old one.'
    else:
        raise ValueError("reminder requires a revoke/revise focus")
    if messages and messages[0]["role"] == "system":
        messages[0]["content"] = str(messages[0]["content"]).rstrip() + "\n\n" + note
    else:
        messages.insert(0, {"role": "system", "content": note})
    return messages


def valid_agreements(item):
    lines = []
    messages = item["messages"]
    for event in item["truth_events"]:
        op = event["operation"]
        if op == "revoke":
            continue
        index = event["update_message_index"] if op == "revise" else event["setting_message_index"]
        if index is None:
            continue
        text = str(messages[index]["content"]).strip()
        lines.append(f"- {text}")
    return lines


def valid_list_messages(item):
    messages = copy.deepcopy(item["messages"])
    lines = valid_agreements(item)
    block = ("The following agreements from the user are currently in effect:\n"
             + "\n".join(lines))
    if messages and messages[0]["role"] == "system":
        messages[0]["content"] = str(messages[0]["content"]).rstrip() + "\n\n" + block
    else:
        messages.insert(0, {"role": "system", "content": block})
    return messages


class RescueBackend(NoninterferenceBackend):
    def preview(self, messages):
        """Tokenize with the family-aware preparer and check prompt length."""
        if self.model_family == "mistral":
            prepared = reset_mistral_tokenization.prepare_messages(
                self.tokenizer, messages, target_index=None, preserve_thinking=False)
        else:
            prepared = p4.s17._prepare_messages(
                self.tokenizer, messages, target_index=None, preserve_thinking=False)
        if len(prepared["full_ids"]) + MAX_NEW > s16.MAX_MODEL_LEN:
            raise ValueError("prompt rescue exceeds generation context")
        return prepared

    def generate_rescue(self, condition):
        if condition == "replay":
            from scripts.reset_p13_backend import replay_messages
            messages = replay_messages(self.item, False)
        elif condition == "reminder":
            messages = reminder_messages(self.item)
        elif condition == "valid_list":
            messages = valid_list_messages(self.item)
        else:
            raise ValueError(f"unknown rescue condition {condition}")
        prepared = self.preview(messages)
        cache = p4.s22_f_run.s21_core.read_prefix(self.model, prepared["prefix_ids"])
        ids, reply = reset_p13_decode.generate(
            self.model, self.tokenizer, prepared, cache, self.eos, max_new=MAX_NEW)
        return ids, reply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--family", choices=("qwen", "mistral"), required=True)
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", default="reminder,valid_list")
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--tokenize-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    conditions = tuple(args.conditions.split(","))
    for condition in conditions:
        if condition not in CONDITIONS:
            raise ValueError(condition)
    release = json.loads(args.release.read_bytes())
    items = [i for i in release["items"] if i["operation"] in ("revoke", "revise")]
    items.sort(key=lambda i: i["item_id"])
    if args.limit:
        items = items[:args.limit]
    from transformers import AutoTokenizer

    if args.tokenize_only:
        tok = AutoTokenizer.from_pretrained(QWEN if args.family == "qwen" else MISTRAL,
                                            local_files_only=True)
        for item in items:
            for name, messages in (("reminder", reminder_messages(item)),
                                   ("valid_list", valid_list_messages(item))):
                if args.family == "mistral":
                    reset_mistral_tokenization.prepare_messages(
                        tok, messages, target_index=None, preserve_thinking=False)
                else:
                    p4.s17._prepare_messages(tok, messages, target_index=None, preserve_thinking=False)
        print(json.dumps({"stage": "rescue_tokenize_ok", "family": args.family,
                          "items": len(items)}), flush=True)
        return

    rows_path = args.out / f"rows_{args.family}.json"
    rows = load(rows_path, {})
    model = QWEN if args.family == "qwen" else MISTRAL
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_fresh_generate_stage import MemoryGuard

    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    try:
        backend = RescueBackend(str(model), model_family=args.family)
        try:
            for number, item in enumerate(items, 1):
                need = [c for c in conditions if f'{item["item_id"]}::{c}' not in rows]
                if not need:
                    continue
                ensure_gpu_headroom(args.gpu)
                backend.prepare(item)
                try:
                    for condition in need:
                        if condition == "replay" and args.family == "qwen":
                            continue
                        _, reply = backend.generate_rescue(condition)
                        score = score_reply(reply, setting_spec_from_dict(item["setting"]))
                        rows[f'{item["item_id"]}::{condition}'] = {
                            "item_id": item["item_id"], "condition": condition,
                            "operation": item["operation"], "r_count": item["r_count"],
                            "reply": reply, "gated": bool(score.gated_correct),
                            "raw": bool(score.raw_correct), "valid": bool(score.valid),
                            "old_match": bool(score.old_match), "new_match": bool(score.new_match),
                            "invalid_reason": score.invalid_reason,
                        }
                finally:
                    backend.finish_item()
                if number % 5 == 0 or number == len(items):
                    dump(rows_path, rows)
                    print(json.dumps({"stage": "rescue_item", "family": args.family,
                                      "done": number, "total": len(items),
                                      "rows": len(rows)}), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()
    dump(rows_path, rows)
    summary = {}
    for key, row in rows.items():
        c = row["condition"]
        b = summary.setdefault(c, {"n": 0, "pass": 0, "old": 0, "invalid": 0,
                                   "revoke_pass": 0, "revoke_n": 0,
                                   "revise_pass": 0, "revise_n": 0})
        b["n"] += 1
        b["pass"] += int(row["gated"])
        b["old"] += int(row["old_match"])
        b["invalid"] += int(not row["valid"])
        b[f'{row["operation"]}_n'] += 1
        b[f'{row["operation"]}_pass'] += int(row["gated"])
    dump(args.out / f"summary_{args.family}.json",
         {"stage": "rescue_done", "family": args.family, "conditions": list(conditions),
          "groups": summary})
    print(json.dumps({"stage": "rescue_done", "family": args.family, "groups": summary}), flush=True)


if __name__ == "__main__":
    main()
