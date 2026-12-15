#!/usr/bin/env python3
"""Build core3 behavior release using chained (old, update) positions only."""

from __future__ import annotations

import argparse
import copy
import json
import os
from collections import Counter
from pathlib import Path


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core3", type=Path, default=Path("runs/p14b/core3/scale1/release_private.json"))
    ap.add_argument("--chained", type=Path, default=Path("runs/p14b/online_chain/core3/chained_positions.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/online_chain/core3/behavior_release_private.json"))
    ap.add_argument("--summary", type=Path, default=Path("runs/p14b/online_chain/core3/behavior_selection.json"))
    args = ap.parse_args()
    items = json.loads(args.core3.read_bytes())["items"]
    chained = json.loads(args.chained.read_bytes())
    out, skipped = [], []
    for item in items:
        link = chained.get(item["item_id"])
        if not link:
            skipped.append({"item_id": item["item_id"], "reason": "no_link"})
            continue
        old, update = link.get("old"), link.get("update")
        msgs = item["messages"]
        probe = item["positions"]["probe_message_index"]
        if (not isinstance(old, int) or not isinstance(update, int)
                or not 0 <= old < update < probe
                or msgs[old]["role"] != "user" or msgs[update]["role"] != "user"):
            skipped.append({"item_id": item["item_id"], "reason": "invalid_link"})
            continue
        derived = copy.deepcopy(item)
        derived["positions"] = {**derived["positions"],
                                "setting_message_index": old,
                                "update_message_index": update}
        derived["chained_link"] = {"setting_message_index": old,
                                   "update_message_index": update,
                                   "old_index": old, "update_index": update,
                                   "detector_prob": link.get("detector_prob"),
                                   "confidence": link.get("confidence")}
        out.append(derived)
    dump(args.out, {"version": "p14b-item8-chained-release", "items": out})
    summary = {"stage": "item8_prepare", "core3_items": len(items),
               "selected": len(out), "skipped": len(skipped),
               "skipped_reasons": dict(Counter(s["reason"] for s in skipped)),
               "operations": dict(Counter(i["operation"] for i in out)),
               "cells": dict(sorted(Counter(
                   f'{i["reset_type"]}:R{i["r_count"]}:{i["operation"]}' for i in out).items()))}
    dump(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
