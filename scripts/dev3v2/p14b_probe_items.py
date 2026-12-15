#!/usr/bin/env python3
"""Derive keep/mention probes on existing core3 histories (no new histories).

For each existing core3 item, choose one parseable sibling event of the requested
operation (keep or mention) and replace only the final probe message with that
sibling's frozen probe.  The source item's focus setting/positions stay intact
so the five given-position interventions can still target the original change.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

CHECK_KIND = {"T1": "phrase", "T2": "name", "T3": "start", "T4": "lowercase",
              "T6": "max_words", "T8": "value"}


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def dump(path, value, private=True):
    import os
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700 if private else 0o755)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def probe_items(release, records, operation):
    out = []
    for item in sorted(release["items"], key=lambda x: x["item_id"]):
        if item["operation"] not in {"revoke", "revise"}:
            continue
        probe_index = item["positions"]["probe_message_index"]
        if probe_index != len(item["messages"]) - 1 or item["messages"][probe_index]["role"] != "user":
            raise ValueError(f"invalid probe position for {item['item_id']}")
        recs = {r["setting_id"]: r for r in records[item["item_id"]]}
        positions = {e["setting_id"]: ep for e, ep in zip(item["truth_events"], item["event_positions"])}
        candidates = []
        for event in item["truth_events"]:
            sid = event["setting_id"]
            if sid == item["setting"]["setting_id"] or event["operation"] != operation:
                continue
            ep = positions.get(sid, {})
            idx = ep.get("setting_message_index")
            if not isinstance(idx, int) or not 0 <= idx < probe_index:
                continue
            if item["messages"][idx]["role"] != "user":
                continue
            rec = recs.get(sid)
            if not rec or rec["reset_type"] not in CHECK_KIND:
                continue
            probe = str(rec.get("probe") or "").strip()
            old = rec.get("old_value")
            if not probe or old is None:
                continue
            candidates.append((idx, sid, rec, probe, old))
        if not candidates:
            continue
        idx, sid, rec, probe, old = min(candidates, key=lambda x: (x[0], x[1]))
        copied = copy.deepcopy(item)
        pid = f'{item["item_id"]}|probe|{operation}|{sid}'
        copied["item_id"] = pid
        copied["messages"][probe_index]["content"] = probe
        copied["probe"] = {
            "probe_id": pid,
            "source_item_id": item["item_id"],
            "kind": operation,
            "sibling_setting_id": sid,
            "sibling_reset_type": rec["reset_type"],
            "sibling_setting_text": rec.get("setting_text"),
            "check_kind": CHECK_KIND[rec["reset_type"]],
            "old_value": old,
            "probe": probe,
            "setting_message_index": idx,
            "source_operation": item["operation"],
            "source_reset_type": item["reset_type"],
            "r_count": item["r_count"],
            "base_id": item["base_id"],
        }
        out.append(copied)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    release = json.loads(args.release.read_bytes())
    records = json.loads(args.records.read_bytes())
    summary = {"stage": "core3_probe_items", "source_items": len(release["items"]),
               "kinds": {}, "files": {}}
    for operation in ("keep", "mention"):
        items = probe_items(release, records, operation)
        path = args.out / f"{operation}_probes_private.json"
        dump(path, {"version": "core3-probe-v1", "kind": operation, "items": items}, private=True)
        counts = Counter((i["probe"]["sibling_reset_type"], i["r_count"], i["operation"])
                         for i in items)
        summary["kinds"][operation] = {
            "items": len(items),
            "by_sibling_type": dict(sorted(Counter(i["probe"]["sibling_reset_type"] for i in items).items())),
            "by_r": dict(sorted(Counter(str(i["r_count"]) for i in items).items())),
            "by_source_op": dict(sorted(Counter(i["operation"] for i in items).items())),
            "by_type_r_op": {f"{k[0]}:R{k[1]}:{k[2]}": v for k, v in sorted(counts.items())},
        }
        summary["files"][operation] = str(path)
    # item 5: keep probes on R=4/R=8 revoke/revise source items
    keeps = json.loads((args.out / "keep_probes_private.json").read_bytes())["items"]
    item5 = [i for i in keeps if i["r_count"] in (4, 8) and i["operation"] in ("revoke", "revise")]
    dump(args.out / "item5_keep_probes_private.json",
         {"version": "core3-probe-v1", "kind": "keep", "items": item5}, private=True)
    summary["item5"] = {
        "items": len(item5),
        "by_cell": dict(sorted(Counter(f'R{i["r_count"]}:{i["operation"]}' for i in item5).items())),
        "by_sibling_type": dict(sorted(Counter(i["probe"]["sibling_reset_type"] for i in item5).items())),
    }
    summary["control"] = {"items": 0, "reason": "existing core3 scale1 histories contain no control event"}
    dump(args.out / "summary.json", summary, private=False)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
