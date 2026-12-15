#!/usr/bin/env python3
"""Prepare sealed keep probes on R=4/R=8 items (no question text printed)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.dev3v2.p14b_probe_items import dump, probe_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path,
                    default=Path("runs/p14b/sealed300_combined/release_private.json"))
    ap.add_argument("--full-records", type=Path,
                    default=Path("runs/p14b/sealed300_full/records_private.json"))
    ap.add_argument("--topup-records", type=Path,
                    default=Path("runs/p14b/sealed300_topup/records_private.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/p14b/sealed"))
    args = ap.parse_args()
    release = json.loads(args.release.read_bytes())
    records = {}
    for p in (args.full_records, args.topup_records):
        records.update(json.loads(p.read_bytes()))
    probes = probe_items(release, records, "keep")
    r48 = [p for p in probes if p.get("r_count") in (4, 8)
           and p.get("operation") in ("revoke", "revise")]
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.out / "keep_probes_r48_private.json"
    dump(path, {"version": "p14b-sealed-probe-v1", "kind": "keep", "items": r48},
         private=True)
    source_r48 = [i for i in release["items"] if i.get("r_count") in (4, 8)
                  and i.get("operation") in ("revoke", "revise")]
    summary = {
        "stage": "p14b_sealed_prepare",
        "release_items": len(release["items"]),
        "r48_source_items": len(source_r48),
        "r48_keep_probes": len(r48),
        "r48_without_keep_probe": len(source_r48) - len(r48),
        "by_source_op": dict(sorted(Counter(i["operation"] for i in r48).items())),
        "by_source_r": dict(sorted(Counter(str(i["r_count"]) for i in r48).items())),
        "by_sibling_type": dict(sorted(Counter(
            i["probe"]["sibling_reset_type"] for i in r48).items())),
        "distinct_base_ids": len({i["base_id"] for i in release["items"]}),
    }
    dump(args.out / "prepare_summary.json", summary, private=False)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
