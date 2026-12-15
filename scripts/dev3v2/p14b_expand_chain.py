#!/usr/bin/env python3
"""Task 3 one-shot evaluation: frozen-threshold online chain on new items.

Uses the item-8 Qwen detector/list-locator forward reader and the frozen
out-of-fold detector thresholds from core3.  The thresholds, model and
reader code are frozen; we only run the forward over the 2077 new changed
items (their histories are unique).  The forward can be sharded across GPUs
over disjoint histories and combined afterwards.

Subcommands:
  run     : run one shard (or the whole release when shard-count=1).
  combine : merge shard chained positions / details into one aggregate report.

Never prints item, question, or message text.  Private position/details files
stay under ``--out`` only.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.dev3v2.p14b_item8_chain import (
    QWEN, chosen_link, dump, evaluate, fold_for, reconstruct, run_forward,
)
from scripts.reset_list_locator_worker import detector_keys, history_digest, locator_keys
from seahaze.reset.private_checkpoints import Checkpoints, digest


def load_release(path):
    """Load release items into histories/labels/meta (changed items only)."""
    items = json.loads(Path(path).read_bytes())["items"]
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
                if op == "mention":
                    lab[update] = "mention"
                elif op in ("revoke", "revise"):
                    lab[update] = "update"
                else:
                    lab[update] = str(op)
        pos = item["positions"]
        meta.append({
            "item_id": item["item_id"], "subset": "expand_new",
            "base_id": item["base_id"], "operation": item["operation"],
            "reset_type": item["reset_type"], "r_count": item["r_count"],
            "hkey": hkey,
            "gold": pos["update_message_index"],
            "setting": pos["setting_message_index"],
            "probe": pos["probe_message_index"],
        })
    return histories, labels, meta


def collect_keys(histories):
    dkeys, lkeys = set(), set()
    for messages in histories.values():
        dkeys.update(detector_keys(messages))
        lkeys.update(locator_keys(messages))
    return sorted(dkeys), sorted(lkeys)


def shard_items(histories, meta, shard_index, shard_count):
    keys = sorted(histories)
    keep = {key for number, key in enumerate(keys) if number % shard_count == shard_index}
    sub_histories = {key: histories[key] for key in keys if key in keep}
    sub_meta = [m for m in meta if m["hkey"] in keep]
    return sub_histories, sub_meta


def load_thresholds(path):
    frozen = json.loads(Path(path).read_bytes())["detector_thresholds"]
    thresholds = {int(k): float(v) for k, v in frozen.items()}
    if set(thresholds) != {0, 1}:
        raise ValueError("frozen thresholds must contain folds 0 and 1")
    return thresholds


def shard_dir(out, shard_index, shard_count):
    if shard_count == 1:
        return out / "single"
    return out / "shards" / f"shard{shard_index}"


def report_from_details(details, chained, thresholds, extra):
    by_reset_op = {}
    by_op = {}
    by_kind = {}
    for d in details:
        for key, bucket in (
            (f'{d["item"].get("reset_type", "?")}:{d["item"].get("operation", "?")}', by_reset_op),
            (d["item"].get("operation", "?"), by_op),
        ):
            b = bucket.setdefault(key, {"n": 0, "gold_correct": 0, "wrong_links": 0,
                                        "all_links": 0, "with_link": 0})
            b["n"] += 1
            b["gold_correct"] += int(bool(d["gold_correct"]))
            b["wrong_links"] += len(d["wrong_links"])
            b["all_links"] += len(d["links"])
            b["with_link"] += int(bool(chained.get(d["item_id"])))
        for link in d["links"]:
            k = by_kind.setdefault(link["kind"], {"links": 0, "wrong": 0})
            k["links"] += 1
            k["wrong"] += int(not link.get("correct"))
    report = {
        "stage": "p14b_expand_chain_report",
        "frozen_thresholds_source": extra["threshold_source"],
        "detector_thresholds": {str(k): v for k, v in sorted(thresholds.items())},
        "items": len(details),
        "unique_histories": extra["unique_histories"],
        "detector_keys": extra["detector_keys"],
        "locator_keys": extra["locator_keys"],
        "with_chosen_link": sum(1 for v in chained.values() if v),
        "no_chosen_link": sum(1 for v in chained.values() if not v),
        "gold_correct": sum(1 for d in details if d["gold_correct"]),
        "wrong_links": sum(len(d["wrong_links"]) for d in details),
        "all_links": sum(len(d["links"]) for d in details),
        "items_with_wrong_link": sum(1 for d in details if d["wrong_links"]),
        "by_op": dict(sorted(by_op.items())),
        "by_reset_op": dict(sorted(by_reset_op.items())),
        "by_kind": dict(sorted(by_kind.items())),
    }
    return report


def run(args):
    histories_all, labels, meta_all = load_release(args.release)
    histories, meta = shard_items(histories_all, meta_all, args.shard_index, args.shard_count)
    dkeys, lkeys = collect_keys(histories)
    thresholds = load_thresholds(args.frozen_report)
    dest = shard_dir(args.out, args.shard_index, args.shard_count)
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    identity = {"stage": "p14b_expand_chain", "model": QWEN, "shard_index": args.shard_index,
                "shard_count": args.shard_count,
                "histories_sha256": digest(sorted(histories))}
    det_identity = {**identity, "part": "detector"}
    loc_identity = {**identity, "part": "locator"}
    with Checkpoints(dest / "detector", det_identity, dkeys) as det_store:
        with Checkpoints(dest / "locator", loc_identity, lkeys) as loc_store:
            if not args.eval_only:
                run_forward(histories, det_store, loc_store, args.gpu,
                            utilization=args.utilization,
                            max_model_len=args.max_model_len,
                            max_num_seqs=args.max_num_seqs,
                            loc_batch=args.loc_batch)
            det_rows, loc_rows = det_store.load(), loc_store.load()
            if len(det_rows) != len(dkeys) or len(loc_rows) != len(lkeys):
                raise ValueError("expand chain forward incomplete")
            records = reconstruct(histories, labels, meta, det_rows, loc_rows, thresholds)
            result = evaluate(records, thresholds)
            chained = {}
            details = []
            for record, detail in zip(records, result["details"], strict=True):
                link = chosen_link(record, thresholds[record["fold"]])
                chained[record["item_id"]] = link
                detail = dict(detail)
                detail["item"] = {
                    "base_id": record["base_id"],
                    "operation": record["operation"],
                    "reset_type": record["reset_type"],
                    "r_count": record["r_count"],
                }
                details.append(detail)
            dump(dest / "chained_positions.json", chained)
            dump(dest / "details_private.json", details)
            report = report_from_details(
                details, chained, thresholds,
                {"threshold_source": str(args.frozen_report),
                 "unique_histories": len(histories),
                 "detector_keys": len(dkeys), "locator_keys": len(lkeys)})
            dump(dest / "report.json", report)
            print(json.dumps({k: report[k] for k in (
                "items", "unique_histories", "detector_keys", "locator_keys",
                "with_chosen_link", "no_chosen_link", "gold_correct", "wrong_links",
                "all_links", "by_op")}, ensure_ascii=False), flush=True)


def combine(args):
    threshold_path = args.frozen_report
    thresholds = load_thresholds(threshold_path)
    chained, details = {}, []
    unique_histories = det_keys = loc_keys = 0
    for index in range(args.shard_count):
        dest = shard_dir(args.out, index, args.shard_count)
        loaded_chained = json.loads((dest / "chained_positions.json").read_bytes())
        loaded_details = json.loads((dest / "details_private.json").read_bytes())
        for key, value in loaded_chained.items():
            if key in chained:
                raise RuntimeError(f"duplicate chained item {key}")
            chained[key] = value
        details.extend(loaded_details)
        rep = json.loads((dest / "report.json").read_bytes())
        unique_histories += rep["unique_histories"]
        det_keys += rep["detector_keys"]
        loc_keys += rep["locator_keys"]
    details.sort(key=lambda d: d["item_id"])
    report = report_from_details(
        details, chained, thresholds,
        {"threshold_source": str(threshold_path), "unique_histories": unique_histories,
         "detector_keys": det_keys, "locator_keys": loc_keys})
    dump(args.out / "chained_positions.json", chained)
    dump(args.out / "details_private.json", details)
    dump(args.out / "report.json", report)
    print(json.dumps({k: report[k] for k in (
        "items", "unique_histories", "detector_keys", "locator_keys",
        "with_chosen_link", "no_chosen_link", "gold_correct", "wrong_links",
        "all_links")}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--release", type=Path,
                   default=Path("runs/p14b/expand/release_new_private.json"))
    p.add_argument("--frozen-report", type=Path,
                   default=Path("runs/p14b/online_chain/core3/report.json"))
    p.add_argument("--out", type=Path, default=Path("runs/p14b/expand/online_chain"))
    p.add_argument("--gpu", default="0")
    p.add_argument("--utilization", type=float, default=0.35)
    p.add_argument("--max-model-len", type=int, default=40960)
    p.add_argument("--max-num-seqs", type=int, default=24)
    p.add_argument("--loc-batch", type=int, default=128)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--eval-only", action="store_true")
    p.set_defaults(func=run)
    c = sub.add_parser("combine")
    c.add_argument("--frozen-report", type=Path,
                   default=Path("runs/p14b/online_chain/core3/report.json"))
    c.add_argument("--out", type=Path, default=Path("runs/p14b/expand/online_chain"))
    c.add_argument("--shard-count", type=int, default=1)
    c.set_defaults(func=combine)
    args = ap.parse_args()
    if args.cmd == "run":
        import os
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    args.func(args)


if __name__ == "__main__":
    main()
