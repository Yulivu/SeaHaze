#!/usr/bin/env python3
"""Frozen-threshold online chain positions for the sealed 300 items.

Uses the item-8 Qwen detector/list-locator forward reader and the frozen
out-of-fold detector thresholds from core3; never refits thresholds and never
prints sealed question text.  Writes private checkpoints/positions only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.dev3v2.p14b_item8_chain import (
    QWEN, chosen_link, collect_keys, dump, evaluate, fold_for,
)
from scripts.dev3v2.p14b_item8_chain import reconstruct as _reconstruct
from scripts.dev3v2.p14b_item8_chain import run_forward
from scripts.reset_list_locator_worker import history_digest
from seahaze.reset.private_checkpoints import Checkpoints, digest


def load_sealed(path):
    items = json.loads(path.read_bytes())["items"]
    histories, labels, meta = {}, {}, []
    for item in items:
        messages = item["messages"]
        hkey = history_digest(messages)
        histories.setdefault(hkey, messages)
        lab = labels.setdefault(hkey, {})
        for event in item.get("truth_events", []):
            setting = event.get("setting_message_index")
            update = event.get("update_message_index")
            op = event.get("operation")
            if setting is not None:
                lab[setting] = "setting"
            if update is not None and update != setting:
                lab[update] = "update" if op in ("revoke", "revise") else str(op)
        pos = item["positions"]
        meta.append({
            "item_id": item["item_id"], "subset": "sealed", "base_id": item["base_id"],
            "operation": item["operation"], "reset_type": item["reset_type"],
            "r_count": item["r_count"], "hkey": hkey,
            "gold": pos["update_message_index"],
            "setting": pos["setting_message_index"],
            "probe": pos["probe_message_index"],
        })
    return histories, labels, meta, len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path,
                    default=Path("runs/p14b/sealed300_combined/release_private.json"))
    ap.add_argument("--frozen-report", type=Path,
                    default=Path("runs/p14b/online_chain/core3/report.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/sealed/online_chain"))
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--utilization", type=float, default=0.35)
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--loc-batch", type=int, default=128)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    histories, labels, meta, n_items = load_sealed(args.release)
    dkeys, lkeys = collect_keys(histories)
    identity = {"stage": "p14b_sealed_chain", "model": QWEN,
                "histories_sha256": digest(sorted(histories))}
    det_identity = {**identity, "part": "detector"}
    loc_identity = {**identity, "part": "locator"}
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    frozen = json.loads(args.frozen_report.read_bytes())["detector_thresholds"]
    thresholds = {int(k): float(v) for k, v in frozen.items()}
    if set(thresholds) != {0, 1}:
        raise ValueError("frozen thresholds must contain folds 0 and 1")
    with Checkpoints(args.out / "detector", det_identity, dkeys) as det_store:
        with Checkpoints(args.out / "locator", loc_identity, lkeys) as loc_store:
            if not args.eval_only:
                run_forward(histories, det_store, loc_store, args.gpu,
                            utilization=args.utilization,
                            max_model_len=args.max_model_len,
                            max_num_seqs=args.max_num_seqs,
                            loc_batch=args.loc_batch)
            det_rows, loc_rows = det_store.load(), loc_store.load()
            if len(det_rows) != len(dkeys) or len(loc_rows) != len(lkeys):
                raise ValueError("sealed chain forward incomplete")
            records = _reconstruct(histories, labels, meta, det_rows, loc_rows, thresholds)
            result = evaluate(records, thresholds)
            chained = {}
            for r in records:
                chained[r["item_id"]] = chosen_link(r, thresholds[r["fold"]])
            report = {
                "stage": "p14b_sealed_chain_report",
                "frozen_thresholds_source": str(args.frozen_report),
                "detector_thresholds": {str(k): v for k, v in thresholds.items()},
                "items": n_items,
                "unique_histories": len(histories),
                "detector_keys": len(dkeys), "locator_keys": len(lkeys),
                "gold_correct": result["gold_correct"],
                "wrong_links": result["wrong_links"],
                "all_links": result["all_links"],
                "non_gold_user_messages": result["non_gold_user_messages"],
                "items_with_wrong_link": result["items_with_wrong_link"],
                "with_chosen_link": sum(1 for v in chained.values() if v),
                "no_chosen_link": sum(1 for v in chained.values() if not v),
                "by_op": result["by_op"],
                "by_kind": result["by_kind"],
            }
            dump(args.out / "report.json", report)
            dump(args.out / "chained_positions.json", chained)
            print(json.dumps({k: report[k] for k in (
                "items", "unique_histories", "detector_thresholds",
                "gold_correct", "wrong_links", "all_links",
                "with_chosen_link", "no_chosen_link", "by_op")},
                ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
