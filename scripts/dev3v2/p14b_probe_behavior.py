#!/usr/bin/env python3
"""Run probe items on Qwen/Mistral with Core3Backend (none or five methods)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.dev3v2.p14b_core3 import MISTRAL, QWEN, Core3Backend
from scripts.dev3v2.p14b_prompt_rescue import RescueBackend
from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict

CAL = {"qwen": "runs/p14b/s1v4/qwen/calibration/qwen",
       "mistral": "runs/p14b/s1v4/mistral/calibration/mistral"}


def dump(path, value):
    import os
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def source_conditions(item):
    base = ["none", "replay-update", "CICM-extended-given", "v-steer-given-action"]
    return base + (["old-zero-given"] if item["operation"] == "revoke" else ["v4-given"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--family", choices=("qwen", "mistral"), required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", default="none", help="none or five")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    args = ap.parse_args()
    data = json.loads(args.items.read_bytes())
    items = data["items"] if isinstance(data, dict) else data
    items.sort(key=lambda x: x["item_id"])
    out = args.out / args.family
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    model = QWEN if args.family == "qwen" else MISTRAL
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_fresh_generate_stage import MemoryGuard

    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    try:
        if args.conditions == "none":
            backend = RescueBackend(str(model), model_family=args.family)
        else:
            backend = Core3Backend(str(model), model_family=args.family,
                                   calibration_dir=Path(CAL[args.family]))
        try:
            for number, item in enumerate(items, 1):
                if args.shard_count > 1 and (number - 1) % args.shard_count != args.shard_index:
                    continue
                wanted = ["none"] if args.conditions == "none" else source_conditions(item)
                need = []
                for cond in wanted:
                    p = out / f'{item["item_id"]}__{cond}.json'
                    if not p.exists():
                        need.append(cond)
                if not need:
                    continue
                ensure_gpu_headroom(args.gpu)
                backend.prepare(item)
                try:
                    for cond in need:
                        _, reply = backend.generate(cond)
                        pm = item["probe"]
                        spec = setting_spec_from_dict({
                            "setting_id": pm["sibling_setting_id"],
                            "reset_type": pm["sibling_reset_type"],
                            "operation": pm["kind"],
                            "ambiguity": "L0",
                            "check_kind": pm["check_kind"],
                            "old_value": pm["old_value"],
                            "new_value": None,
                            "probe": pm["probe"],
                        })
                        sc = score_reply(reply, spec)
                        row = {
                            "item_id": item["item_id"], "source_item_id": pm["source_item_id"],
                            "model": args.family, "condition": cond,
                            "probe_kind": pm["kind"], "sibling_reset_type": pm["sibling_reset_type"],
                            "source_operation": item["operation"],
                            "source_reset_type": item["reset_type"], "r_count": item["r_count"],
                            "reply": reply, "gated": bool(sc.gated_correct),
                            "raw": bool(sc.raw_correct), "valid": bool(sc.valid),
                            "old_match": bool(sc.old_match), "new_match": bool(sc.new_match),
                            "invalid_reason": sc.invalid_reason,
                        }
                        dump(out / f'{item["item_id"]}__{cond}.json', row)
                finally:
                    backend.finish_item()
                if number % 5 == 0 or number == len(items):
                    print(json.dumps({"phase": "probe_behavior", "family": args.family,
                                      "done": number, "total": len(items)}), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()
    rows = [json.loads(p.read_bytes()) for p in sorted(out.glob("*.json"))
            if p.name != "summary.json"]
    summary = {}
    for row in rows:
        key = f'{row["condition"]}:{row["probe_kind"]}:{row["sibling_reset_type"]}:R{row["r_count"]}'
        b = summary.setdefault(key, {"n": 0, "pass": 0, "valid": 0})
        b["n"] += 1
        b["pass"] += int(row["gated"])
        b["valid"] += int(row["valid"])
    dump(out / "summary.json", {"stage": "probe_behavior", "family": args.family,
                                 "conditions": args.conditions, "groups": summary})
    print(json.dumps({"phase": "probe_behavior_done", "family": args.family,
                      "groups": summary}), flush=True)


if __name__ == "__main__":
    main()
