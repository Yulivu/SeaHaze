#!/usr/bin/env python3
"""Sealed-evaluation rehearsal on 12 random linked core3 revoke/revise items.

One command launches both Qwen (GPU 0) and Mistral (GPU 1) workers, each
running prompt-only methods through vLLM and attention methods through the
local HF backend.  All 12 x 2 position sets x 6 methods x 2 models rows are
checkpointed atomically; rerunning resumes by skipping existing rows and
regenerates RESULT.md automatically.  Never reads sealed question files.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import subprocess
import sys
from pathlib import Path

from scripts.dev3v2.p14b_core3 import MISTRAL, QWEN
from scripts.dev3v2.p14b_prompt_rescue import reminder_messages
from scripts.reset_p13_backend import replay_messages

DEFAULT_OUT = Path("runs/p14b/rehearsal")
CORE_RELEASE = Path("runs/p14b/core3/scale1/release_private.json")
CHAINED = Path("runs/p14b/online_chain/core3/chained_positions.json")
SEED = "20261215-rehearsal-12"
CAL = {"qwen": "runs/p14b/s1v4/qwen/calibration/qwen",
       "mistral": "runs/p14b/s1v4/mistral/calibration/mistral"}
METHODS = (("none", "不干预"), ("replay", "重放"), ("reminder", "系统提醒"),
           ("CICM", "CICM"), ("V-Steer", "V-Steer"), ("ours", "我们的方法"))
PROMPT_METHODS = ("none", "replay", "reminder")
ATTENTION = {
    "CICM": "CICM-extended-given",
    "V-Steer": "v-steer-given-action",
    "ours": None,
}


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def dump(path, value, chmod=0o700):
    path.parent.mkdir(parents=True, exist_ok=True, mode=chmod)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def select_items(seed=SEED):
    release = load(CORE_RELEASE)
    chained = load(CHAINED)
    pooled = [it for it in release["items"]
              if it["operation"] in ("revoke", "revise") and chained.get(it["item_id"])]
    rng = random.Random(seed)
    chosen = []
    for op in ("revoke", "revise"):
        pool = sorted([it for it in pooled if it["operation"] == op],
                      key=lambda x: x["item_id"])
        rng.shuffle(pool)
        chosen.extend(pool[:6])
    chosen.sort(key=lambda x: x["item_id"])
    if len(chosen) != 12:
        raise RuntimeError(f"expected 12 rehearsal items, got {len(chosen)}")
    return chosen, chained


def effective_item(item, chained, mode):
    copied = copy.deepcopy(item)
    if mode == "given":
        return copied
    link = chained[item["item_id"]]
    copied["positions"]["setting_message_index"] = link["old"]
    copied["positions"]["update_message_index"] = link["update"]
    copied["chained_link"] = link
    return copied


def prompt_messages(item, method):
    if method == "none":
        return copy.deepcopy(item["messages"])
    if method == "replay":
        return replay_messages(item, False)
    if method == "reminder":
        return reminder_messages(item)
    raise ValueError(method)


def attention_condition(item, method):
    cond = ATTENTION[method]
    if cond is None:
        return "old-zero-given" if item["operation"] == "revoke" else "v4-given"
    return cond


def vllm_config(family):
    from scripts.dev3v2.p14b_prompt_rescue import MISTRAL as M, QWEN as Q
    if family == "qwen":
        return {"model": Q, "kwargs": {"enable_thinking": False}, "max_new": 256, "util": 0.50}
    if family == "mistral":
        return {"model": M, "kwargs": None, "max_new": 256, "util": 0.50}
    raise ValueError(family)


def build_attention_backend(model, family):
    import torch
    from scripts import reset_mistral_tokenization, s26_detect38, s29_methods, s31_version
    from scripts import reset_p13_backend as p13
    from scripts import s16_attention as s16
    from scripts import s12_vsteer
    from scripts.reset_dev3_given_backend import synthetic_calibration
    from scripts.reset_noninterference_backend import NoninterferenceBackend
    from seahaze.reset.p7_action_span import action_token_span

    class RehearsalBackend(NoninterferenceBackend):
        def __init__(self, model_path, *, model_family):
            super().__init__(model_path, model_family=model_family)
            try:
                self.heads = [(layer, head) for layer in self.full_layers
                              for head in range(self.num_attention_heads)]
                cal_dir = Path(CAL[model_family])
                cal_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                selection = s12_vsteer._discover_heads(
                    self.model, self.tokenizer, self.structure,
                    synthetic_calibration(), cal_dir, "value")
                self.selected_heads = s12_vsteer._selected_heads(
                    selection["stats_private"],
                    n_q=int(self.structure["num_attention_heads"]),
                    n_kv=int(self.structure["num_key_value_heads"]))
                if not self.selected_heads:
                    raise ValueError("V-Steer calibration selected no heads")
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
                raise ValueError("rehearsal prompt exceeds generation context")
            target = item["positions"]["setting_message_index"]
            update = item["positions"]["update_message_index"]
            messages = item["messages"]
            if (not isinstance(target, int) or isinstance(target, bool)
                    or not isinstance(update, int) or isinstance(update, bool)
                    or not 0 <= target < update < len(messages) - 1
                    or messages[target]["role"] != "user"
                    or messages[update]["role"] != "user"):
                raise ValueError("invalid rehearsal positions")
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
                start, end = base["message_token_spans"][target]
                if not start <= low < high <= end:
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
            if condition == "v-steer-given-action":
                update, action = self.rule["update"], self.rule["action"]
                length = len(self.base["full_ids"])
                a_mask = s12_vsteer._span_mask(length, update[0], update[-1] + 1)
                b_mask = s12_vsteer._span_mask(length, action[0], action[-1] + 1)
                return s12_vsteer._vsteer_generate(
                    self.model, self.tokenizer, self.base, self.selected_heads,
                    a_mask, b_mask, self.eos, p13.MAX_NEW)
            if condition == "old-zero-given":
                import math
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
                        g=16, max_new=p13.MAX_NEW, eos=self.eos, user_mask=mask,
                    )
                finally:
                    s31_version.version_sub = original
            if condition in ("none", "CICM-extended-given", "v4-given"):
                return super().generate(condition)
            raise ValueError(f"unknown rehearsal condition {condition}")

    return RehearsalBackend(str(model), model_family=family)


def row_path(out, family, mode, item_id, method):
    return out / "rows" / family / mode / f"{item_id}__{method}.json"


def prompt_phase(args, items, chained):
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom

    todo = [(mode, item, method)
            for mode in ("given", "chained") for item in items
            for method in PROMPT_METHODS
            if not row_path(args.out, args.family, mode, item["item_id"], method).exists()]
    if not todo:
        print(json.dumps({"stage": "rehearsal_prompt_skip", "family": args.family,
                          "reason": "all rows present"}), flush=True)
        return
    cfg = vllm_config(args.family)
    guard = MemoryGuard(str(args.gpu))
    guard.thread.start()
    try:
        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=cfg["model"], gpu_memory_utilization=cfg["util"],
            max_num_seqs=16, max_model_len=32768,
            chat_template_kwargs=cfg["kwargs"] or None))
        for mode in ("given", "chained"):
            for item in items:
                eff = effective_item(item, chained, mode)
                for method in PROMPT_METHODS:
                    path = row_path(args.out, args.family, mode, item["item_id"], method)
                    if path.exists():
                        continue
                    ensure_gpu_headroom(str(args.gpu))
                    msgs = prompt_messages(eff, method)
                    out = provider.generate(
                        [{"messages": msgs}], max_new_tokens=cfg["max_new"],
                        seed=20261212, temperature=0)[0]
                    score = score_reply(out.text, setting_spec_from_dict(item["setting"]))
                    status = str(out.provider_status or "")
                    row = {
                        "item_id": item["item_id"], "model": args.family,
                        "mode": mode, "method": method,
                        "operation": item["operation"], "reset_type": item["reset_type"],
                        "r_count": item["r_count"], "positions": eff["positions"],
                        "chained_link": eff.get("chained_link"),
                        "reply": out.text, "gated": bool(score.gated_correct),
                        "raw": bool(score.raw_correct), "valid": bool(score.valid),
                        "old_match": bool(score.old_match), "new_match": bool(score.new_match),
                        "invalid_reason": score.invalid_reason,
                        "input_tokens": int(out.input_tokens),
                        "output_tokens": int(out.output_tokens),
                        "max_new_tokens": cfg["max_new"],
                        "provider_status": status,
                        "truncated": status == "length" or int(out.output_tokens) >= cfg["max_new"],
                    }
                    dump(path, row)
                    print(json.dumps({"stage": "rehearsal_prompt", "family": args.family,
                                      "mode": mode, "method": method,
                                      "item": item["item_id"]}), flush=True)
        del provider
    finally:
        guard.stop.set()


def attention_phase(args, items, chained):
    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom

    todo = []
    for mode in ("given", "chained"):
        for item in items:
            for method in ("CICM", "V-Steer", "ours"):
                if not row_path(args.out, args.family, mode, item["item_id"], method).exists():
                    todo.append((mode, item["item_id"], method))
    if not todo:
        print(json.dumps({"stage": "rehearsal_attention_skip", "family": args.family,
                          "reason": "all rows present"}), flush=True)
        return
    model = QWEN if args.family == "qwen" else MISTRAL
    guard = MemoryGuard(str(args.gpu))
    guard.thread.start()
    try:
        backend = build_attention_backend(model, args.family)
        try:
            for mode in ("given", "chained"):
                for item in items:
                    eff = effective_item(item, chained, mode)
                    needs = []
                    for method in ("CICM", "V-Steer", "ours"):
                        path = row_path(args.out, args.family, mode, item["item_id"], method)
                        if not path.exists():
                            needs.append((method, path))
                    if not needs:
                        continue
                    ensure_gpu_headroom(str(args.gpu))
                    backend.prepare(eff)
                    try:
                        for method, path in needs:
                            cond = attention_condition(eff, method)
                            _, reply = backend.generate(cond)
                            score = score_reply(reply, setting_spec_from_dict(item["setting"]))
                            row = {
                                "item_id": item["item_id"], "model": args.family,
                                "mode": mode, "method": method,
                                "backend_condition": cond,
                                "operation": item["operation"], "reset_type": item["reset_type"],
                                "r_count": item["r_count"], "positions": eff["positions"],
                                "chained_link": eff.get("chained_link"),
                                "auto_action_span": bool(getattr(backend, "auto_span", False)),
                                "reply": reply, "gated": bool(score.gated_correct),
                                "raw": bool(score.raw_correct), "valid": bool(score.valid),
                                "old_match": bool(score.old_match),
                                "new_match": bool(score.new_match),
                                "invalid_reason": score.invalid_reason,
                            }
                            dump(path, row)
                            print(json.dumps({"stage": "rehearsal_attention",
                                              "family": args.family, "mode": mode,
                                              "method": method,
                                              "item": item["item_id"]}), flush=True)
                    finally:
                        backend.finish_item()
        finally:
            backend.close()
    finally:
        guard.stop.set()


def aggregate(out, seed=SEED):
    items, chained = select_items(seed)
    counts = {}
    missing = []
    for family in ("qwen", "mistral"):
        for mode in ("given", "chained"):
            for method, _ in METHODS:
                rows = []
                for item in items:
                    p = row_path(out, family, mode, item["item_id"], method)
                    if not p.exists():
                        missing.append(str(p))
                        continue
                    rows.append(load(p))
                counts[f"{family}:{mode}:{method}"] = {
                    "n": len(rows),
                    "pass": sum(bool(r["gated"]) for r in rows),
                    "valid": sum(bool(r["valid"]) for r in rows),
                    "truncated": sum(bool(r.get("truncated", False)) for r in rows),
                }
    result = {
        "stage": "p14b_rehearsal", "seed": seed, "selected_items": 12,
        "selected_ops": {op: sum(1 for i in items if i["operation"] == op)
                         for op in ("revoke", "revise")},
        "pool_linked_core3": 339, "rows_expected": 288,
        "rows_present": 288 - len(missing), "missing": missing,
        "counts": counts,
    }
    lines = [
        "# 封存评测演练 RESULT", "",
        "- 随机种子：`%s`；从 core3 有链出位置的 339 题（撤回 167 / 改口 172）中"
        "按操作分层随机抽 6 撤回 + 6 改口，共 12 题。" % seed,
        "- 两套位置：给定位置（gold）与在线链出位置（沿用第 8 项 `chained_positions.json`）；"
        "六方法：不干预、重放、系统提醒、CICM、V-Steer、我们的方法（撤回 old-zero-given / 改口 v4-given）。",
        "- 一条命令：`python scripts/dev3v2/p14b_rehearsal.py`；断点续跑：已有行文件自动跳过；"
        "结束时自动汇总本文件。",
        f"- 行文件：{288 - len(missing)}/288 已生成；缺失 {len(missing)}。",
        "", "| 模型 | 位置 | 方法 | 正确/12 | 有效/12 | 截断 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for family in ("qwen", "mistral"):
        for mode, mode_cn in (("given", "给定位置"), ("chained", "链出位置")):
            for method, method_cn in METHODS:
                c = counts[f"{family}:{mode}:{method}"]
                lines.append(f"| {family} | {mode_cn} | {method_cn} | "
                             f"{c['pass']}/{c['n']} | {c['valid']}/{c['n']} | {c['truncated']} |")
    lines.append("")
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")
    dump(out / "result.json", result, chmod=0o755)
    print(json.dumps({"stage": "rehearsal_result", "rows_present": 288 - len(missing),
                      "missing": len(missing)}), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", default=SEED)
    ap.add_argument("--mode", default="all",
                    choices=("all", "worker", "prompt", "attention", "aggregate"))
    ap.add_argument("--family", choices=("qwen", "mistral"), default=None)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--worker", action="store_true")
    args = ap.parse_args()
    items, chained = select_items(args.seed)
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.mode == "aggregate":
        aggregate(args.out, args.seed)
        return
    if args.mode == "all":
        if args.family is not None:
            raise ValueError("--mode all launches both families; omit --family")
        procs = []
        for fam, gpu in (("qwen", "0"), ("mistral", "1")):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu
            cmd = [sys.executable, str(Path(__file__).resolve()), "--mode", "worker",
                   "--family", fam, "--gpu", gpu, "--out", str(args.out), "--seed", args.seed]
            procs.append(subprocess.Popen(cmd, env=env))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise SystemExit(f"rehearsal worker failed: {codes}")
        aggregate(args.out, args.seed)
        return
    if args.family is None:
        raise ValueError("--family required for phase/worker modes")
    if args.mode in ("worker", "prompt") and os.environ.get("CUDA_VISIBLE_DEVICES") is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.mode == "worker":
        for phase in ("prompt", "attention"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()),
                            "--mode", phase, "--family", args.family,
                            "--gpu", str(args.gpu), "--out", str(args.out),
                            "--seed", args.seed], check=True, env=os.environ.copy())
        return
    if args.mode == "prompt":
        prompt_phase(args, items, chained)
    elif args.mode == "attention":
        attention_phase(args, items, chained)


if __name__ == "__main__":
    main()
