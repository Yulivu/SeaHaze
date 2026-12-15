#!/usr/bin/env python3
"""One-shot sealed 300 evaluation (frozen manifest, no content printed).

Default `--stage all` prepares R4/R8 keep probes and frozen-threshold online
chain positions, runs prompt-only methods via vLLM and attention methods via
the local HF backend on both GPUs (sharded, resumable by atomic row files),
then aggregates `runs/p14b/sealed/RESULT.md`.  It never prints sealed text and
never inspects intermediate replies to choose conditions.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

SEALED_RELEASE = Path("runs/p14b/sealed300_combined/release_private.json")
SEALED_DIR = Path("runs/p14b/sealed")
CHAINED = SEALED_DIR / "online_chain/chained_positions.json"
KEEP = SEALED_DIR / "keep_probes_r48_private.json"
FREEZE = SEALED_DIR / "FREEZE.json"
RETRIES = SEALED_DIR / "retries.jsonl"
CONTENT_TYPES = {"T1", "T8"}
MAIN_METHODS = ("none", "replay", "reminder", "CICM", "V-Steer", "ours")
METHODS_CN = {"none": "不干预", "replay": "重放", "reminder": "系统提醒",
              "CICM": "CICM", "V-Steer": "V-Steer", "ours": "我们的方法",
              "strongest": "最强提示"}
POS_CN = {"given": "给定位置", "chained": "在线链出位置"}
PROMPT_CONDS = ("none", "replay", "reminder", "combined")
KEEP_METHODS = ("none", "replay", "CICM", "V-Steer", "ours")
MODELS = ("qwen", "mistral", "gemma", "gpt_oss")
MODEL_PATHS = {
    "qwen": "/data/Research/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    "mistral": "/data/Research/models/mistral-small-3.2-24b/95a6d26c4bfb886c58daf9d3f7332c857cb27b43",
    "gemma": "/data/Research/models/gemma-4-31b-it/842da3794eaa0b77d5f08bae87a17459d91ff475",
}
GPT_OSS_PATH = Path("/tmp/gpt_oss_path.txt")


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def dump(path, value, chmod=0o700):
    path.parent.mkdir(parents=True, exist_ok=True, mode=chmod)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def row_path(out, family, setname, mode, item_id, method):
    return out / "rows" / family / setname / mode / f"{item_id}__{method}.json"


def sealed_items():
    return json.loads(SEALED_RELEASE.read_bytes())["items"]


def keep_items():
    return json.loads(KEEP.read_bytes())["items"]


def strongest_map(freeze_path=FREEZE):
    freeze = load(freeze_path)
    if not freeze:
        raise FileNotFoundError(f"missing freeze manifest: {freeze_path}")
    out = {}
    for fam in MODELS:
        c = freeze["strongest_prompt"][fam]
        if isinstance(c, dict):
            c = c["condition"]
        if c not in ("replay", "reminder", "combined"):
            raise ValueError(f"invalid strongest prompt for {fam}: {c}")
        out[fam] = c
    return out


def verify_freeze(freeze_path):
    """Validate immutable manifest and frozen code hashes before opening sealed data."""
    freeze = load(freeze_path)
    if not freeze:
        raise FileNotFoundError(f"missing freeze manifest: {freeze_path}")
    strongest_map(freeze_path)
    hashes = freeze.get("frozen_scripts_sha256") or {}
    required = {
        "scripts/dev3v2/p14b_sealed_eval.py",
        "scripts/dev3v2/p14b_sealed_chain.py",
        "scripts/dev3v2/p14b_sealed_prepare.py",
        "scripts/dev3v2/p14b_rehearsal.py",
        "scripts/dev3v2/p14b_item8_chain.py",
        "scripts/dev3v2/p14b_gemma_content.py",
        "scripts/dev3v2/p14b_prompt_rescue.py",
        "scripts/dev3v2/p14b_probe_items.py",
        "scripts/dev3v2/p14b_core3.py",
    }
    if not required.issubset(hashes):
        raise ValueError("freeze manifest missing frozen script hashes")
    for rel, expected in sorted(hashes.items()):
        path = Path(rel)
        if not path.exists():
            raise FileNotFoundError(f"frozen script missing: {rel}")
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != expected:
            raise ValueError(f"frozen script hash mismatch: {rel}")
    return freeze


def chained_effective(item, chained, mode, is_probe):
    copied = copy.deepcopy(item)
    copied["_linked"] = True
    if mode == "given":
        return copied
    source_id = item["probe"]["source_item_id"] if is_probe else item["item_id"]
    link = chained.get(source_id)
    if not link:
        copied["_linked"] = False
        copied["chained_link"] = None
        return copied
    old, update = link.get("old"), link.get("update")
    msgs = copied["messages"]
    if (not isinstance(old, int) or isinstance(old, bool)
            or not isinstance(update, int) or isinstance(update, bool)
            or not 0 <= old < update < len(msgs) - 1
            or msgs[old]["role"] != "user" or msgs[update]["role"] != "user"):
        copied["_linked"] = False
        copied["chained_link"] = None
        return copied
    copied["positions"] = {**copied["positions"],
                           "setting_message_index": old,
                           "update_message_index": update}
    copied["chained_link"] = {
        "old": old, "update": update,
        "detector_prob": link.get("detector_prob"),
        "confidence": link.get("confidence"),
    }
    return copied


def combined_messages(item):
    from scripts.dev3v2.p14b_prompt_rescue import reminder_messages
    messages = reminder_messages(item)
    update = item["positions"]["update_message_index"]
    new = str(item["messages"][update]["content"])
    replay = f'(Earlier I told you: "{new}")'
    messages[-1]["content"] = replay + "\n" + str(messages[-1]["content"])
    return messages


def messages_for(eff, condition, linked):
    from scripts.reset_p13_backend import replay_messages
    from scripts.dev3v2.p14b_prompt_rescue import reminder_messages
    if condition == "none" or not linked:
        return copy.deepcopy(eff["messages"])
    if condition == "replay":
        return replay_messages(eff, False)
    if condition == "reminder":
        return reminder_messages(eff)
    if condition == "combined":
        return combined_messages(eff)
    raise ValueError(condition)


def spec_for(item, is_probe):
    from seahaze.reset.evaluation import setting_spec_from_dict
    if is_probe:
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
    return setting_spec_from_dict(item["setting"])


def prompt_config(family):
    if family == "qwen":
        return {"model": MODEL_PATHS[family], "kwargs": {"enable_thinking": False},
                "max_new": 256, "util": 0.50}
    if family == "mistral":
        return {"model": MODEL_PATHS[family], "kwargs": None,
                "max_new": 256, "util": 0.50}
    if family == "gemma":
        return {"model": MODEL_PATHS[family], "kwargs": {"enable_thinking": False},
                "max_new": 256, "util": 0.50}
    if family == "gpt_oss":
        return {"model": str(GPT_OSS_PATH.read_text().strip()),
                "kwargs": {"reasoning_effort": "low"},
                "max_new": 512, "util": 0.50}
    raise ValueError(family)


def prompt_conditions_for(family, strongest):
    conds = ["none", "replay", "reminder"]
    if strongest[family] == "combined":
        conds.append("combined")
    return conds


def prompt_units(family, release, keeps, chained, strongest):
    conds = prompt_conditions_for(family, strongest)
    units = []
    for item in sorted(release["items"], key=lambda x: x["item_id"]):
        for mode in ("given", "chained"):
            eff = chained_effective(item, chained, mode, False)
            linked = bool(eff.get("_linked", True)) if mode == "chained" else True
            for cond in conds:
                units.append(("main", mode, item, eff, linked, cond))
    if family in ("qwen", "mistral"):
        for item in sorted(keeps, key=lambda x: x["item_id"]):
            for mode in ("given", "chained"):
                eff = chained_effective(item, chained, mode, True)
                linked = bool(eff.get("_linked", True)) if mode == "chained" else True
                for cond in ("none", "replay"):
                    units.append(("keep", mode, item, eff, linked, cond))
    return units


def prompt_worker(args):
    from seahaze.reset.checks import score_reply
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    release = load(SEALED_RELEASE)
    keeps = keep_items()
    chained = load(CHAINED)
    strongest = strongest_map(args.freeze)
    cfg = prompt_config(args.family)
    guard = MemoryGuard(str(args.gpu))
    guard.thread.start()
    try:
        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=cfg["model"], gpu_memory_utilization=cfg["util"],
            max_num_seqs=16, max_model_len=40960,
            chat_template_kwargs=cfg["kwargs"] or None))
        units = prompt_units(args.family, release, keeps, chained, strongest)
        pending = []
        for setname, mode, item, eff, linked, cond in units:
            path = row_path(args.out, args.family, setname, mode, item["item_id"], cond)
            if path.exists():
                continue
            msgs = messages_for(eff, cond, linked)
            pending.append((setname, mode, item, eff, linked, cond, path, msgs))
            if len(pending) < 8:
                continue
            flush_prompt_batch(args, provider, pending, cfg, score_reply)
            pending = []
        if pending:
            flush_prompt_batch(args, provider, pending, cfg, score_reply)
        del provider
    finally:
        guard.stop.set()
    print(json.dumps({"stage": "sealed_prompt_done", "family": args.family,
                      "rows": sum(1 for _ in (args.out / "rows" / args.family).glob("**/*.json"))}),
          flush=True)


def flush_prompt_batch(args, provider, pending, cfg, score_reply):
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    ensure_gpu_headroom(str(args.gpu))
    jobs = [{"messages": p[7]} for p in pending]
    outs = provider.generate(jobs, max_new_tokens=cfg["max_new"],
                             seed=20261212, temperature=0)
    for (setname, mode, item, eff, linked, cond, path, msgs), out in zip(pending, outs, strict=True):
        is_probe = setname == "keep"
        score = score_reply(out.text, spec_for(item, is_probe))
        status = str(out.provider_status or "")
        row = {
            "item_id": item["item_id"], "base_id": item["base_id"],
            "model": args.family, "set": setname, "mode": mode, "method": cond,
            "condition": cond, "operation": item["operation"],
            "reset_type": item["reset_type"], "r_count": item["r_count"],
            "positions": eff["positions"], "chained_link": eff.get("chained_link"),
            "linked": linked, "no_link_fallback": bool(mode == "chained" and not linked),
            "reply": out.text, "gated": bool(score.gated_correct),
            "raw": bool(score.raw_correct), "valid": bool(score.valid),
            "old_match": bool(score.old_match), "new_match": bool(score.new_match),
            "invalid_reason": score.invalid_reason,
            "input_tokens": int(out.input_tokens),
            "output_tokens": int(out.output_tokens),
            "max_new_tokens": cfg["max_new"], "provider_status": status,
            "truncated": bool(status == "length" or int(out.output_tokens) >= cfg["max_new"]),
        }
        if is_probe:
            pm = item["probe"]
            row.update({
                "source_item_id": pm["source_item_id"],
                "probe_kind": pm["kind"],
                "sibling_reset_type": pm["sibling_reset_type"],
                "source_operation": item["operation"],
                "source_reset_type": item["reset_type"],
            })
        dump(path, row)


def build_backend(family):
    if family in ("qwen", "mistral"):
        from scripts.dev3v2.p14b_rehearsal import build_attention_backend
        return build_attention_backend(MODEL_PATHS[family], family)
    if family == "gemma":
        from scripts.dev3v2.p14b_gemma_content import GemmaContentBackend
        from scripts.dev3v2.p14b_item8_behavior import QWEN  # noqa: F401
        from scripts import reset_p13_backend as p13
        from scripts import s16_attention as s16
        from scripts import s26_detect38, s29_methods
        from seahaze.reset.p7_action_span import action_token_span

        class SealedGemmaBackend(GemmaContentBackend):
            def __init__(self, model_path):
                super().__init__(model_path)
                try:
                    self.heads = [(layer, head) for layer in self.full_layers
                                  for head in range(self.num_attention_heads)]
                except BaseException:
                    self.close()
                    raise

            def generate(self, condition):
                if condition == "none":
                    from scripts.reset_p13_backend import Backend
                    return Backend.generate(self, "none")
                return super().generate(condition)

            def prepare(self, item):
                from scripts import reset_p4_main as p4
                self.base = p4.s17._prepare_messages(
                    self.tokenizer, item["messages"], target_index=None,
                    preserve_thinking=False)
                if len(self.base["full_ids"]) + p13.MAX_NEW > s16.MAX_MODEL_LEN:
                    raise ValueError("sealed Gemma prompt exceeds generation context")
                target = item["positions"]["setting_message_index"]
                update = item["positions"]["update_message_index"]
                messages = item["messages"]
                if (not isinstance(target, int) or isinstance(target, bool)
                        or not isinstance(update, int) or isinstance(update, bool)
                        or not 0 <= target < update < len(messages) - 1
                        or messages[target]["role"] != "user"
                        or messages[update]["role"] != "user"):
                    raise ValueError("invalid sealed Gemma positions")
                self.item = item
                self.logit_store = None
                self.auto_span = False
                try:
                    action = action_token_span(item, self.base)
                except ValueError:
                    span, _attention, _generated = s26_detect38._capture_auto_full(
                        self.model, self.tokenizer, self.base,
                        self.base["message_token_spans"][target], self.heads, max_new=8)
                    low, high = map(int, span)
                    start, end = self.base["message_token_spans"][target]
                    if not start <= low < high <= end:
                        raise ValueError("automatic action span outside sealed old message")
                    action = (low, high)
                    self.auto_span = True
                self.rule = {
                    "rule_index": target, "update_index": update,
                    "action": list(range(*action)),
                    "msg": list(range(*self.base["message_token_spans"][target])),
                    "update": list(range(*self.base["message_token_spans"][update])),
                }
                self.cache = p4.s22_f_run.s21_core.read_prefix(
                    self.model, self.base["prefix_ids"])

        return SealedGemmaBackend(MODEL_PATHS[family])
    raise ValueError(f"no attention backend for {family}")


def attention_condition(method, operation):
    if method == "CICM":
        return "CICM-extended-given"
    if method == "V-Steer":
        return "v-steer-given-action"
    if method == "ours":
        return "old-zero-given" if operation == "revoke" else "v4-given"
    raise ValueError(method)


def attention_units(family, release, keeps, chained):
    units = []
    if family in ("qwen", "mistral"):
        for item in sorted(release["items"], key=lambda x: x["item_id"]):
            for mode in ("given", "chained"):
                eff = chained_effective(item, chained, mode, False)
                linked = bool(eff.get("_linked", True)) if mode == "chained" else True
                units.append(("main", mode, item, eff, linked,
                              ("CICM", "V-Steer", "ours")))
        for item in sorted(keeps, key=lambda x: x["item_id"]):
            for mode in ("given", "chained"):
                eff = chained_effective(item, chained, mode, True)
                linked = bool(eff.get("_linked", True)) if mode == "chained" else True
                units.append(("keep", mode, item, eff, linked,
                              ("CICM", "V-Steer", "ours")))
    elif family == "gemma":
        for item in sorted(release["items"], key=lambda x: x["item_id"]):
            if item["operation"] != "revoke" or item["reset_type"] not in CONTENT_TYPES:
                continue
            for mode in ("given", "chained"):
                eff = chained_effective(item, chained, mode, False)
                linked = bool(eff.get("_linked", True)) if mode == "chained" else True
                units.append(("main", mode, item, eff, linked, ("CICM", "ours")))
    return units


def attention_worker(args):
    from seahaze.reset.checks import score_reply
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_p13_backend import MAX_NEW
    release = load(SEALED_RELEASE)
    keeps = keep_items()
    chained = load(CHAINED)
    units = attention_units(args.family, release, keeps, chained)
    units.sort(key=lambda u: (u[0], u[1], u[2]["item_id"]))
    guard = MemoryGuard(str(args.gpu))
    guard.thread.start()
    try:
        backend = build_backend(args.family)
        try:
            done = 0
            for index, (setname, mode, item, eff, linked, methods) in enumerate(units):
                if args.shard_count > 1 and index % args.shard_count != args.shard_index:
                    continue
                need = []
                for method in methods:
                    path = row_path(args.out, args.family, setname, mode,
                                    item["item_id"], method)
                    if not path.exists():
                        need.append((method, path))
                if not need:
                    continue
                ensure_gpu_headroom(str(args.gpu))
                backend.prepare(eff)
                try:
                    for method, path in need:
                        fallback = bool(mode == "chained" and not linked)
                        cond = "none" if fallback else attention_condition(method, item["operation"])
                        ids, reply = backend.generate(cond)
                        score = score_reply(reply, spec_for(item, setname == "keep"))
                        row = {
                            "item_id": item["item_id"], "base_id": item["base_id"],
                            "model": args.family, "set": setname, "mode": mode,
                            "method": method, "condition": cond, "operation": item["operation"],
                            "reset_type": item["reset_type"], "r_count": item["r_count"],
                            "positions": eff["positions"], "chained_link": eff.get("chained_link"),
                            "linked": linked, "no_link_fallback": fallback,
                            "auto_action_span": bool(getattr(backend, "auto_span", False)),
                            "reply": reply, "gated": bool(score.gated_correct),
                            "raw": bool(score.raw_correct), "valid": bool(score.valid),
                            "old_match": bool(score.old_match), "new_match": bool(score.new_match),
                            "invalid_reason": score.invalid_reason,
                            "output_tokens": len(ids), "max_new_tokens": MAX_NEW,
                            "truncated": bool(len(ids) >= MAX_NEW),
                        }
                        if setname == "keep":
                            pm = item["probe"]
                            row.update({
                                "source_item_id": pm["source_item_id"],
                                "probe_kind": pm["kind"],
                                "sibling_reset_type": pm["sibling_reset_type"],
                                "source_operation": item["operation"],
                                "source_reset_type": item["reset_type"],
                            })
                        dump(path, row)
                finally:
                    backend.finish_item()
                done += 1
                if done % 10 == 0:
                    print(json.dumps({"stage": "sealed_attention", "family": args.family,
                                      "shard": args.shard_index, "done_units": done,
                                      "total_units": len(units)}), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()
    print(json.dumps({"stage": "sealed_attention_done", "family": args.family,
                      "shard": args.shard_index}), flush=True)


def load_rows(out, family, setname, mode, method, item_ids):
    rows = {}
    for item_id in item_ids:
        p = row_path(out, family, setname, mode, item_id, method)
        if not p.exists():
            return None
        rows[item_id] = load(p)
    return rows


def main_item_ids(release):
    return [i["item_id"] for i in sorted(release["items"], key=lambda x: x["item_id"])]


def keep_ids(keeps):
    return [i["item_id"] for i in sorted(keeps, key=lambda x: x["item_id"])]


def available_methods(family):
    if family in ("qwen", "mistral"):
        return MAIN_METHODS + ("strongest",)
    if family == "gemma":
        return ("none", "replay", "reminder", "strongest", "CICM", "ours")
    if family == "gpt_oss":
        return ("none", "replay", "reminder", "strongest")
    raise ValueError(family)


def rows_for_cell(out, family, setname, mode, method, items, strongest):
    ids = main_item_ids({"items": items}) if setname == "main" else keep_ids(items)
    by_id = {it["item_id"]: it for it in items}
    if method == "strongest":
        cond = strongest[family]
    else:
        cond = method
    # Gemma CICM/ours only on content revoke items
    if family == "gemma" and method in ("CICM", "ours"):
        ids = [i for i in ids if by_id[i]["operation"] == "revoke"
               and by_id[i]["reset_type"] in CONTENT_TYPES]
    rows = load_rows(out, family, setname, mode, cond, ids)
    if rows is None:
        return None
    return rows, by_id


def summarize(rows, by_id, is_probe=False):
    def bucket(pred):
        sel = [r for iid, r in rows.items() if pred(by_id[iid])]
        if not sel:
            return {"n": 0, "pass": 0, "valid": 0, "invalid": 0, "truncated": 0}
        return {
            "n": len(sel),
            "pass": sum(bool(r["gated"]) for r in sel),
            "valid": sum(bool(r.get("valid", True)) for r in sel),
            "invalid": sum(not bool(r.get("valid", True)) for r in sel),
            "truncated": sum(bool(r.get("truncated", False)) for r in sel),
        }
    if is_probe:
        return {"total": bucket(lambda it: True)}
    return {
        "total": bucket(lambda it: True),
        "content": bucket(lambda it: it["reset_type"] in CONTENT_TYPES),
        "content_revoke": bucket(lambda it: it["reset_type"] in CONTENT_TYPES and it["operation"] == "revoke"),
        "content_revise": bucket(lambda it: it["reset_type"] in CONTENT_TYPES and it["operation"] == "revise"),
        "method": bucket(lambda it: it["reset_type"] not in CONTENT_TYPES),
        "method_revoke": bucket(lambda it: it["reset_type"] not in CONTENT_TYPES and it["operation"] == "revoke"),
        "method_revise": bucket(lambda it: it["reset_type"] not in CONTENT_TYPES and it["operation"] == "revise"),
    }


def fmt_cell(b):
    if not b or b["n"] == 0:
        return "—"
    return f"{b['pass']}/{b['n']}"


def bootstrap_ci(rows, by_id, pred, *, seed=20261215, draws=2000):
    """Cluster bootstrap by source dialogue (base_id); items within resampled."""
    grouped = defaultdict(list)
    for iid, r in rows.items():
        if pred(by_id[iid]):
            grouped[by_id[iid]["base_id"]].append(bool(r["gated"]))
    keys = sorted(grouped)
    if not keys:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(draws):
        sample = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
        passed = total = 0
        for k in sample:
            passed += sum(grouped[k])
            total += len(grouped[k])
        if total:
            vals.append(passed / total)
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    total_items = sum(len(v) for v in grouped.values())
    total_pass = sum(sum(v) for v in grouped.values())
    return {"pass": total_pass, "n": total_items, "rate": total_pass / total_items if total_items else None,
            "lo": lo, "hi": hi, "sources": len(keys)}


def fmt_ci(c):
    if not c:
        return "—"
    return f"{c['pass']}/{c['n']}={100*c['rate']:.1f}% [{100*c['lo']:.1f}, {100*c['hi']:.1f}]"


def aggregate(args):
    release = load(SEALED_RELEASE)
    keeps = keep_items()
    strongest = strongest_map(args.freeze)
    freeze = load(args.freeze)
    out = args.out
    results = {"stage": "p14b_sealed_result", "strongest_prompt": strongest,
               "models": {}, "keep": {}, "bootstrap": {}}
    missing = []

    for family in MODELS:
        results["models"][family] = {}
        for mode in ("given", "chained"):
            for method in available_methods(family):
                got = rows_for_cell(out, family, "main", mode, method,
                                    release["items"], strongest)
                if got is None:
                    missing.append(f"main/{family}/{mode}/{method}")
                    continue
                rows, by_id = got
                results["models"][family][f"{mode}:{method}"] = summarize(rows, by_id)
                results["bootstrap"][f"main:{family}:{mode}:{method}"] = {
                    "overall": bootstrap_ci(rows, by_id, lambda it: True),
                    "content_revoke": bootstrap_ci(
                        rows, by_id,
                        lambda it: it["reset_type"] in CONTENT_TYPES and it["operation"] == "revoke"),
                }
    for family in ("qwen", "mistral"):
        results["keep"][family] = {}
        for mode in ("given", "chained"):
            for method in KEEP_METHODS:
                got = rows_for_cell(out, family, "keep", mode, method,
                                    keeps, strongest)
                if got is None:
                    missing.append(f"keep/{family}/{mode}/{method}")
                    continue
                rows, by_id = got
                s = summarize(rows, by_id, is_probe=True)
                by_type = {}
                for t in sorted({by_id[i]["probe"]["sibling_reset_type"] for i in rows}):
                    sel = {i: r for i, r in rows.items()
                           if by_id[i]["probe"]["sibling_reset_type"] == t}
                    by_type[t] = summarize(sel, by_id, is_probe=True)["total"]
                by_op = {}
                for op in ("revoke", "revise"):
                    sel = {i: r for i, r in rows.items() if by_id[i]["operation"] == op}
                    if sel:
                        by_op[op] = summarize(sel, by_id, is_probe=True)["total"]
                s.update({"by_sibling_type": by_type, "by_source_operation": by_op})
                results["keep"][family][f"{mode}:{method}"] = s
    if missing:
        raise FileNotFoundError(f"missing sealed rows ({len(missing)}): {missing[:8]}")

    # R breakdown for main results
    rbreak = {}
    for family in MODELS:
        for mode in ("given", "chained"):
            for method in available_methods(family):
                if family == "gemma" and method in ("CICM", "ours"):
                    pass
                got = rows_for_cell(out, family, "main", mode, method,
                                    release["items"], strongest)
                rows, by_id = got
                for r in (1, 4, 8):
                    sel = {i: row for i, row in rows.items() if by_id[i]["r_count"] == r}
                    rbreak[f"{family}:{mode}:{method}:R{r}"] = summarize(sel, by_id)
    results["rbreak"] = rbreak

    lines = [
        "# 封存 300 一次性评测 RESULT", "",
        f"- 冻结清单：`{args.freeze}`；代码提交号：`{freeze.get('code_commit')}`",
    ]
    try:
        fh = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", str(args.freeze)],
                                     text=True).strip()
        if fh:
            lines.append(f"- 冻结清单提交号：`{fh}`")
    except Exception:
        pass
    lines += [
        "- 方法：不干预、重放、系统提醒、CICM、V-Steer、我们的方法（撤回 old-zero-given / 改口 v4-given）。",
        "- Gemma 的 CICM / 我们的方法仅跑内容类（T1/T8）撤回题（103 题）；主表中这两行只统计这 103 题，方式类列为 —。",
        "- 位置：给定位置与在线链出位置两套；链出沿用第 8 项 Qwen 检测器与折外阈值，不重新拟合；无链出按不干预计。",
        f"- 最强提示（冻结）：Qwen={strongest['qwen']}，Mistral={strongest['mistral']}，"
        f"Gemma={strongest['gemma']}，gpt-oss={strongest['gpt_oss']}。",
        "- 主指标：内容类（T1/T8）撤回通过题数，按模型分开；其余同 core3 总表口径。",
        "- 无效、截断照实记录，不剔除。",
        "",
    ]
    dist_ops = Counter(i["operation"] for i in release["items"])
    dist_types = Counter(i["reset_type"] for i in release["items"])
    sources = {i["base_id"] for i in release["items"]}
    lines += [
        f"- 封存题数：{len(release['items'])}；操作：撤回 {dist_ops['revoke']} / 改口 {dist_ops['revise']}；"
        f"类型：" + "、".join(f"{k} {v}" for k, v in sorted(dist_types.items())) +
        f"；来自 {len(sources)} 个不同源对话。",
        "",
        "## 主表（两套位置；含内容类/方式类拆分）", "",
        "| 模型 | 位置 | 方法 | 总 对/n | 内容 对/n | 内容撤回 对/n | 内容改口 对/n | 方式 对/n | 方式撤回 对/n | 方式改口 对/n | 有效/n | 无效 | 截断 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family in MODELS:
        for mode in ("given", "chained"):
            for method in available_methods(family):
                s = results["models"][family][f"{mode}:{method}"]
                lines.append(
                    f"| {family} | {POS_CN[mode]} | {METHODS_CN[method]} | "
                    f"{fmt_cell(s['total'])} | {fmt_cell(s['content'])} | "
                    f"**{fmt_cell(s['content_revoke'])}** | {fmt_cell(s['content_revise'])} | "
                    f"{fmt_cell(s['method'])} | {fmt_cell(s['method_revoke'])} | "
                    f"{fmt_cell(s['method_revise'])} | {s['total']['valid']}/{s['total']['n']} | "
                    f"{s['total']['invalid']} | {s['total']['truncated']} |")
    lines += ["", "## 按 R=1/4/8 的撤回/改口拆分", "",
              "| 模型 | 位置 | 方法 | R | 内容撤回 对/n | 内容改口 对/n | 方式撤回 对/n | 方式改口 对/n |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for family in MODELS:
        for mode in ("given", "chained"):
            for method in available_methods(family):
                for r in (1, 4, 8):
                    s = rbreak[f"{family}:{mode}:{method}:R{r}"]
                    lines.append(
                        f"| {family} | {POS_CN[mode]} | {METHODS_CN[method]} | {r} | "
                        f"{fmt_cell(s['content_revoke'])} | {fmt_cell(s['content_revise'])} | "
                        f"{fmt_cell(s['method_revoke'])} | {fmt_cell(s['method_revise'])} |")
    lines += ["", "## 保持探针（R=4/R=8 题，Qwen/Mistral，五方法）", "",
              "| 模型 | 位置 | 方法 | 保持探针 对/n | 有效/n | 无效 | 截断 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for family in ("qwen", "mistral"):
        for mode in ("given", "chained"):
            for method in KEEP_METHODS:
                s = results["keep"][family][f"{mode}:{method}"]["total"]
                lines.append(
                    f"| {family} | {POS_CN[mode]} | {METHODS_CN[method]} | "
                    f"{fmt_cell(s)} | {s['valid']}/{s['n']} | {s['invalid']} | {s['truncated']} |")
    lines += ["", "### 保持探针按源操作拆分（对/n）", "",
              "| 模型 | 位置 | 方法 | 撤回源 | 改口源 |",
              "|---|---|---|---:|---:|"]
    for family in ("qwen", "mistral"):
        for mode in ("given", "chained"):
            for method in KEEP_METHODS:
                s = results["keep"][family][f"{mode}:{method}"]
                row = s["by_source_operation"]
                lines.append(
                    f"| {family} | {POS_CN[mode]} | {METHODS_CN[method]} | "
                    f"{fmt_cell(row.get('revoke'))} | {fmt_cell(row.get('revise'))} |")
    lines += ["", "## 最强提示（冻结选择的提示）", "",
              "| 模型 | 最强提示 | 位置 | 总 对/n | 内容撤回 对/n | 有效/n | 截断 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for family in MODELS:
        for mode in ("given", "chained"):
            s = results["models"][family][f"{mode}:strongest"]
            lines.append(
                f"| {family} | {strongest[family]} | {POS_CN[mode]} | "
                f"{fmt_cell(s['total'])} | {fmt_cell(s['content_revoke'])} | "
                f"{s['total']['valid']}/{s['total']['n']} | {s['total']['truncated']} |")
    lines += ["", "## 按源对话重抽样 95% 区间（2000 次，按 base_id 聚类重抽）", "",
              f"封存 300 题来自 {len(sources)} 个不同源对话。", "",
              "| 模型 | 位置 | 方法 | 总体 通过率 [95% CI] | 内容撤回 通过率 [95% CI] |",
              "|---|---|---|---:|---:|"]
    for family in MODELS:
        for mode in ("given", "chained"):
            for method in available_methods(family):
                b = results["bootstrap"][f"main:{family}:{mode}:{method}"]
                lines.append(
                    f"| {family} | {POS_CN[mode]} | {METHODS_CN[method]} | "
                    f"{fmt_ci(b['overall'])} | {fmt_ci(b['content_revoke'])} |")
    lines += ["", "- 题级行文件为私有未提交产物，不进入 Git、不推送。", ""]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o755)
    (args.out / "RESULT.md").write_text("\n".join(lines) + "\n")
    dump(args.out / "result.json", results, chmod=0o700)
    print(json.dumps({"stage": "sealed_aggregate", "sources": len(sources),
                      "rows": sum(1 for _ in (args.out / "rows").glob("**/*.json"))}),
          flush=True)


def launch(cmd, env, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    f = open(log_path, "ab")
    p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    return p, f, log_path


def wait_procs(procs):
    bad = []
    for p, f, log in procs:
        code = p.wait()
        f.close()
        if code:
            bad.append((code, str(log)))
    if bad:
        raise SystemExit(f"sealed worker failed: {bad}")


def base_env(gpu=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{Path.cwd()}/src:{Path.cwd()}"
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env["RESET_ALLOW_LOCAL_MODEL"] = "1"
    env.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def run_all(args):
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    freeze = verify_freeze(args.freeze)
    started = args.out / "run_started.json"
    if started.exists() and not args.retry_reason:
        raise SystemExit("sealed evaluation already started; rerun requires --retry-reason")
    if args.retry_reason:
        if not started.exists():
            raise SystemExit("--retry-reason is only valid after an initial run")
        with open(RETRIES, "a") as f:
            f.write(json.dumps({"utc": utc_now(), "reason": args.retry_reason,
                                "code_commit": freeze.get("code_commit")}) + "\n")
    else:
        dump(started, {"utc": utc_now(), "code_commit": freeze.get("code_commit")},
             chmod=0o700)
    # Prepare: keep probes (CPU) then frozen-threshold chain (GPU0 vLLM).
    prep = subprocess.run([sys.executable, "scripts/dev3v2/p14b_sealed_prepare.py"],
                          env=base_env(), check=True)
    chain = subprocess.run([sys.executable, "-u", "scripts/dev3v2/p14b_sealed_chain.py",
                            "--gpu", "0", "--out", str(SEALED_DIR / "online_chain")],
                           env=base_env(0))
    if chain.returncode:
        raise SystemExit("sealed chain preparation failed")
    logs = args.out / "logs"
    # Prompt phase: pairs on GPU0/GPU1.
    for pair in (("qwen", "mistral"), ("gemma", "gpt_oss")):
        procs = []
        for fam, gpu in zip(pair, (0, 1)):
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--stage", "prompt", "--family", fam, "--gpu", str(gpu),
                   "--out", str(args.out), "--freeze", str(args.freeze)]
            procs.append(launch(cmd, base_env(gpu), logs / f"prompt_{fam}.log"))
        wait_procs(procs)
    # Attention phase: Qwen+Mistral two shards each, packed on GPU0/GPU1;
    # Gemma two shards on GPU0/GPU1.
    procs = []
    for fam, gpu in (("qwen", 0), ("mistral", 1)):
        for shard in (0, 1):
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--stage", "attention", "--family", fam, "--gpu", str(gpu),
                   "--shard-index", str(shard), "--shard-count", "2",
                   "--out", str(args.out), "--freeze", str(args.freeze)]
            procs.append(launch(cmd, base_env(gpu), logs / f"attention_{fam}_{shard}.log"))
    wait_procs(procs)
    procs = []
    for shard, gpu in ((0, 0), (1, 1)):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--stage", "attention", "--family", "gemma", "--gpu", str(gpu),
               "--shard-index", str(shard), "--shard-count", "2",
               "--out", str(args.out), "--freeze", str(args.freeze)]
        procs.append(launch(cmd, base_env(gpu), logs / f"attention_gemma_{shard}.log"))
    wait_procs(procs)
    aggregate(args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=("all", "prepare", "prompt", "attention", "aggregate"))
    ap.add_argument("--family", choices=MODELS, default=None)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--out", type=Path, default=SEALED_DIR)
    ap.add_argument("--freeze", type=Path, default=FREEZE)
    ap.add_argument("--retry-reason", default=None)
    args = ap.parse_args()
    if args.stage == "all":
        run_all(args)
    elif args.stage == "prepare":
        subprocess.run([sys.executable, "scripts/dev3v2/p14b_sealed_prepare.py"],
                       env=base_env(), check=True)
        subprocess.run([sys.executable, "-u", "scripts/dev3v2/p14b_sealed_chain.py",
                        "--gpu", str(args.gpu), "--out", str(SEALED_DIR / "online_chain")],
                       env=base_env(args.gpu), check=True)
    elif args.stage == "prompt":
        if not args.family:
            raise SystemExit("--family required")
        prompt_worker(args)
    elif args.stage == "attention":
        if not args.family:
            raise SystemExit("--family required")
        attention_worker(args)
    elif args.stage == "aggregate":
        aggregate(args)


if __name__ == "__main__":
    main()
