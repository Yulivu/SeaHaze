#!/usr/bin/env python3
"""P14b section 3: dev3 revise items via chained (predicted) positions.

For each dev3 revise item, choose the highest-confidence link predicted by
the online chain (detector + list locator) from ``predictions.json`` and run
none / v4-selected / CICM-selected with SelectedBackend.  Items with no
predicted link fall back to none for every condition (generated once).

Resumable: one JSON file per item/condition.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

QWEN = "/data/Research/models/qwen3.8-27b/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
CONDITIONS = ("none", "v4-selected", "CICM-selected")


def dump(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def chosen_pair(pred):
    links = pred.get("links") or []
    if not links:
        return None
    best = max(links, key=lambda l: (l.get("confidence", 0.0), l.get("update", -1)))
    return {"old_index": best["old"], "update_index": best["update"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gpu", default="1")
    args = ap.parse_args()
    release = json.loads(args.release.read_bytes())
    items = [i for i in release["items"] if i["operation"] == "revise"]
    items.sort(key=lambda i: i["item_id"])
    preds = json.loads(args.predictions.read_bytes())
    out = args.out / "behavior"
    out.mkdir(mode=0o700, parents=True, exist_ok=True)

    from seahaze.reset.checks import score_reply
    from seahaze.reset.evaluation import setting_spec_from_dict
    from scripts.reset_fresh_generate_stage import MemoryGuard
    from scripts.reset_p11_a_dev import ensure_gpu_headroom
    from scripts.reset_list_selected_backend import SelectedBackend

    guard = MemoryGuard(args.gpu)
    guard.thread.start()
    backend = None
    try:
        backend = SelectedBackend(QWEN, model_family="qwen")
        for number, item in enumerate(items, 1):
            item_id = item["item_id"]
            pair = chosen_pair(preds.get(item_id, {}))
            paths = {c: out / f"{item_id}__{c}.json" for c in CONDITIONS}
            if all(p.exists() for p in paths.values()):
                continue
            ensure_gpu_headroom(args.gpu)
            backend.prepare({"messages": item["messages"], "predicted_pair": pair})
            try:
                if all(p.exists() for p in paths.values()):
                    continue
                if pair is None:
                    need = [c for c in CONDITIONS if not paths[c].exists()]
                    ids, reply = backend.generate("none")
                    score = score_reply(reply, setting_spec_from_dict(item["setting"]))
                    for condition in need:
                        dump(paths[condition], {
                            "item_id": item_id, "condition": condition,
                            "chained_pair": pair, "r_count": item["r_count"],
                            "operation": item["operation"], "reply": reply,
                            "gated": bool(score.gated_correct), "raw": bool(score.raw_correct),
                            "valid": bool(score.valid), "old_match": bool(score.old_match),
                            "new_match": bool(score.new_match),
                            "invalid_reason": score.invalid_reason})
                else:
                    for condition in CONDITIONS:
                        if paths[condition].exists():
                            continue
                        ids, reply = backend.generate(condition)
                        score = score_reply(reply, setting_spec_from_dict(item["setting"]))
                        dump(paths[condition], {
                            "item_id": item_id, "condition": condition,
                            "chained_pair": pair, "r_count": item["r_count"],
                            "operation": item["operation"], "reply": reply,
                            "gated": bool(score.gated_correct), "raw": bool(score.raw_correct),
                            "valid": bool(score.valid), "old_match": bool(score.old_match),
                            "new_match": bool(score.new_match),
                            "invalid_reason": score.invalid_reason})
            finally:
                backend.finish_item()
            print(json.dumps({"stage": "s3_selected", "done": number,
                              "total": len(items), "pair": pair is not None}), flush=True)
    finally:
        if backend is not None and hasattr(backend, "model"):
            backend.close()
        guard.stop.set()

    rows = [json.loads(p.read_bytes()) for p in sorted(out.glob("*.json"))
            if p.name != "summary.json"]
    summary = {}
    for row in rows:
        key = f'R{row["r_count"]}:{row["condition"]}'
        b = summary.setdefault(key, {"n": 0, "pass": 0, "invalid": 0,
                                     "chained_pair": 0})
        b["n"] += 1
        b["pass"] += int(row["gated"])
        b["invalid"] += int(not row["valid"])
        b["chained_pair"] += int(row["chained_pair"] is not None)
    dump(args.out / "summary.json", {"stage": "s3_selected_done", "groups": summary})
    print(json.dumps({"stage": "s3_selected_done", "groups": summary}), flush=True)


if __name__ == "__main__":
    main()
