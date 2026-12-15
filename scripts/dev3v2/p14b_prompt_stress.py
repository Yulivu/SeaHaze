#!/usr/bin/env python3
"""Strongest prompt stress test on 150 content-class revoke items.

Runs only the new/missing prompt conditions needed for the 4-model table:
  combined  -- replay of the revocation message + system reminder with old text
  baselines -- none / replay / reminder for the new 83 Gemma/gpt-oss rows when
               --baseline-new-only is set (old 67 rows are reused by the report)
No thinking mode is run: gpt-oss stays at reasoning_effort=low.
All generation uses greedy decoding (temperature=0, seed=20261212) and records
validity / truncation counts honestly.  Rows are atomically checkpointed.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from scripts.dev3v2.p14b_core3 import MISTRAL, QWEN
from scripts.dev3v2.p14b_core3_swap import GEMMA, GPT_OSS
from scripts.dev3v2.p14b_prompt_rescue import reminder_messages
from scripts.reset_p13_backend import replay_messages

CONTENT = {"T1", "T8"}
CONDITIONS = ("none", "replay", "reminder", "combined")
CFG = {
    "qwen": {"model": QWEN, "kwargs": {"enable_thinking": False},
             "max_new": 256, "util": 0.55},
    "mistral": {"model": MISTRAL, "kwargs": None,
                "max_new": 256, "util": 0.55},
    "gemma": {"model": GEMMA, "kwargs": {"enable_thinking": False},
              "max_new": 256, "util": 0.55},
    "gpt_oss": {"model": None, "kwargs": {"reasoning_effort": "low"},
                "max_new": 512, "util": 0.55},
}


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def combined_messages(item):
    messages = reminder_messages(item)
    update = item["positions"]["update_message_index"]
    new = str(item["messages"][update]["content"])
    replay = f'(Earlier I told you: "{new}")'
    messages[-1]["content"] = replay + "\n" + str(messages[-1]["content"])
    return messages


def messages_for(item, condition):
    if condition == "none":
        return copy.deepcopy(item["messages"])
    if condition == "replay":
        return replay_messages(item, False)
    if condition == "reminder":
        return reminder_messages(item)
    if condition == "combined":
        return combined_messages(item)
    raise ValueError(condition)


def config_for(backend, condition):
    """Return immutable generation config for backend (no thinking)."""
    del condition
    cfg = dict(CFG[backend])
    if backend == "gpt_oss":
        cfg["model"] = GPT_OSS.read_text().strip()
    cfg["model"] = str(cfg["model"])
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=tuple(CFG), required=True)
    ap.add_argument("--old-release", type=Path,
                    default=Path("runs/p14b/core3/scale1/release_private.json"))
    ap.add_argument("--new-release", type=Path,
                    default=Path("runs/p14b/content_style/core3_content_extra/release_private.json"))
    ap.add_argument("--conditions", required=True,
                    help="comma list from none,replay,reminder,combined")
    ap.add_argument("--baseline-new-only", action="store_true",
                    help="for none/replay/reminder only run new-83 items")
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/prompt_stress"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    for cond in conditions:
        if cond not in CONDITIONS:
            raise ValueError(cond)
    if "thinking" in conditions:
        raise ValueError("thinking mode has been removed from this stress test")

    old_items = [i for i in load(args.old_release)["items"]
                 if i["operation"] == "revoke" and i["reset_type"] in CONTENT]
    new_items = [i for i in load(args.new_release)["items"]
                 if i["operation"] == "revoke" and i["reset_type"] in CONTENT]
    items = sorted([(i, "old67") for i in old_items] + [(i, "new83") for i in new_items],
                   key=lambda x: (x[1] != "old67", x[0]["item_id"]))
    if args.smoke:
        # smoke only conditions/one item per condition, never for formal results
        pass
    rows_path = args.out / args.backend / f"rows_{args.backend}.json"
    rows = load(rows_path, {})

    todo = []
    for item, seg in items:
        if args.baseline_new_only and seg == "old67" and any(
                c in ("none", "replay", "reminder") for c in conditions):
            wanted = [c for c in conditions
                      if not (c in ("none", "replay", "reminder"))]
        else:
            wanted = conditions
        for cond in wanted:
            key = f'{item["item_id"]}::{cond}'
            if key not in rows:
                todo.append((item, seg, cond))
    if args.smoke:
        seen = set()
        todo = [x for x in todo if not (x[2] in seen or seen.add(x[2]))][:args.smoke]
    if not todo:
        print(json.dumps({"stage": "prompt_stress", "backend": args.backend,
                          "rows": len(rows), "todo": 0}), flush=True)
        return
    from seahaze.reset.runner import LocalRuntimeConfig, VLLMTextProvider
    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom

    guard = MemoryGuard(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    guard.thread.start()
    # Only one generation config per process is expected; verify.
    configs = {c: config_for(args.backend, c) for _, _, c in todo}
    sigs = {(json.dumps(c["kwargs"], sort_keys=True), c["max_new"]) for c in configs.values()}
    if len(sigs) != 1:
        raise ValueError("multiple generation configs in one run; split conditions")
    cfg = next(iter(configs.values()))
    util = args.gpu_memory_utilization or cfg["util"]
    try:
        provider = VLLMTextProvider(LocalRuntimeConfig(
            model_path=cfg["model"], gpu_memory_utilization=util,
            max_num_seqs=args.max_num_seqs, max_model_len=args.max_model_len,
            chat_template_kwargs=cfg["kwargs"] or None))
        # group by condition so provider init is reused
        for cond in conditions:
            chunk_jobs = [(it, seg, c) for it, seg, c in todo if c == cond]
            for start in range(0, len(chunk_jobs), args.batch):
                chunk = chunk_jobs[start:start + args.batch]
                ensure_gpu_headroom(os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
                jobs = [{"messages": messages_for(item, cond)} for item, _, _ in chunk]
                outs = provider.generate(jobs, max_new_tokens=cfg["max_new"],
                                         seed=20261212, temperature=0)
                for (item, seg, c), out in zip(chunk, outs, strict=True):
                    score = score_reply(out.text, setting_spec_from_dict(item["setting"]))
                    status = str(out.provider_status or "")
                    truncated = status == "length" or int(out.output_tokens) >= cfg["max_new"]
                    rows[f'{item["item_id"]}::{c}'] = {
                        "item_id": item["item_id"], "segment": seg,
                        "model": args.backend, "condition": c,
                        "operation": item["operation"], "reset_type": item["reset_type"],
                        "r_count": item["r_count"], "reply": out.text,
                        "gated": bool(score.gated_correct), "raw": bool(score.raw_correct),
                        "valid": bool(score.valid), "old_match": bool(score.old_match),
                        "new_match": bool(score.new_match),
                        "invalid_reason": score.invalid_reason,
                        "input_tokens": int(out.input_tokens),
                        "output_tokens": int(out.output_tokens),
                        "max_new_tokens": cfg["max_new"],
                        "provider_status": status, "truncated": bool(truncated),
                        "chat_template_kwargs": cfg["kwargs"],
                    }
                dump(rows_path, rows)
                done = min(start + len(chunk), len(chunk_jobs))
                print(json.dumps({"stage": "prompt_stress", "backend": args.backend,
                                  "condition": cond, "done": done,
                                  "total": len(chunk_jobs)}), flush=True)
        dump(rows_path, rows)
    finally:
        guard.stop.set()
    print(json.dumps({"stage": "prompt_stress_done", "backend": args.backend,
                      "rows": len(rows), "todo_start": len(todo)}), flush=True)


if __name__ == "__main__":
    main()
