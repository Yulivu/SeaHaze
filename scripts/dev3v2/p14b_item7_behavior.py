#!/usr/bin/env python3
"""Item 7 five-method behavior with operation-specific ours condition.

Revoke runs old-zero-given; revise runs v4-given.  Avoids generating the
unused opposite ours condition so each item needs exactly five conditions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.dev3v2.p14b_core3 import MISTRAL, QWEN, Core3Backend

CONDS = {
    "revoke": ["none", "replay-update", "CICM-extended-given",
               "v-steer-given-action", "old-zero-given"],
    "revise": ["none", "replay-update", "CICM-extended-given",
               "v-steer-given-action", "v4-given"],
}
CAL = {"qwen": "runs/p14b/s1v4/qwen/calibration/qwen",
       "mistral": "runs/p14b/s1v4/mistral/calibration/mistral"}


def dump(path, value):
    import os
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--family", choices=("qwen", "mistral"), required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    args = ap.parse_args()
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict

    items = json.loads((args.run / "release_private.json").read_bytes())["items"]
    out = args.run / "behavior" / args.family
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    model = QWEN if args.family == "qwen" else MISTRAL
    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    done = 0
    try:
        backend = Core3Backend(str(model), model_family=args.family,
                               calibration_dir=Path(CAL[args.family]))
        try:
            for number, item in enumerate(items, 1):
                if args.shard_count > 1 and (number - 1) % args.shard_count != args.shard_index:
                    continue
                wanted = CONDS[item["operation"]]
                need = [c for c in wanted if not (out / f'{item["item_id"]}__{c}.json').exists()]
                if not need:
                    continue
                ensure_gpu_headroom(args.gpu)
                backend.prepare(item)
                try:
                    for condition in need:
                        _, reply = backend.generate(condition)
                        score = score_reply(reply, setting_spec_from_dict(item["setting"]))
                        row = {"item_id": item["item_id"], "model": args.family, "condition": condition,
                               "r_count": item["r_count"], "operation": item["operation"],
                               "reset_type": item["reset_type"], "reply": reply,
                               "gated": bool(score.gated_correct), "raw": bool(score.raw_correct),
                               "valid": bool(score.valid), "old_match": bool(score.old_match),
                               "new_match": bool(score.new_match),
                               "invalid_reason": score.invalid_reason}
                        dump(out / f'{item["item_id"]}__{condition}.json', row)
                finally:
                    backend.finish_item()
                done += 1
                if done % 2 == 0 or number == len(items):
                    print(json.dumps({"phase": "item7_behavior", "family": args.family,
                                      "items_done_this_shard": done, "shard": args.shard_index}), flush=True)
        finally:
            backend.close()
    finally:
        guard.stop.set()


if __name__ == "__main__":
    main()
