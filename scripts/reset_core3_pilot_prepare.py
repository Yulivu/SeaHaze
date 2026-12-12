#!/usr/bin/env python3
"""Prepare item-level demo/core3 pilot event plans without calling models."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from scripts.reset_active_rejudge import private_create
from scripts.reset_core3_construction import strict_events
from scripts.reset_core3_pilot_plan import make_plan
from scripts.reset_core3_source_preflight import check_ids
from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from seahaze.reset.fresh_assembly import has_fresh_turn_boundaries
from seahaze.reset.fresh_batch import prepare_fresh_batch
from seahaze.reset.fresh_source import load_fresh_core3_demo_sources
from seahaze.reset.types import Operation


def prepare_candidates(assignments, *, table, cues):
    """Keep failures as records, never silently replace a seed or source."""
    if (not isinstance(cues, dict) or set(cues) != set(P7_ALLOWED_OPERATIONS)
            or any(not isinstance(value, str) or not value.strip() for value in cues.values())):
        raise ValueError("explicit per-type mention cue map required")
    candidates, rejected = prepare_fresh_batch(assignments, phrase_table=table, index_limit=None,
                                                allow_source_reuse=True)
    records = [{"assignment": row["assignment"], "status": "event_plan_rejected"} for row in rejected]
    for candidate in candidates:
        mentions = {event.setting_id: cues[event.reset_type.value] for event in candidate["events"]
                    if event.operation == Operation.MENTION}
        try:
            events = strict_events(candidate["events"], mentions)
        except ValueError as exc:
            if str(exc) != "invalid cue or cue exposes the old value":
                raise
            records.append({"assignment": candidate["assignment"], "status": "mention_cue_rejected"})
            continue
        records.append({"assignment": candidate["assignment"], "status": "event_plan_only",
                        "events": [asdict(event) for event in events], "probe": candidate["probe"]})
    records.sort(key=lambda row: row["assignment"]["pilot_index"])
    if len(records) != len(assignments):
        raise ValueError("pilot preparation coverage mismatch")
    return records


def create(*, source, ids, plan, table, audited_table, audit, cues, out, commit):
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or out.exists():
        raise ValueError("invalid commit or existing output")
    summary = json.loads((plan / "summary.json").read_bytes())
    assignments = json.loads((plan / "plan_private.json").read_bytes())["assignments"]
    split = summary.get("split")
    if summary.get("stage") != "pilot_plan_only" or split not in {"demo", "core3"}:
        raise ValueError("invalid pilot plan provenance")
    splits = check_ids(ids)
    id_path = ids / f"{split}.jsonl"
    raw_ids = id_path.read_bytes()
    if hashlib.sha256(raw_ids).hexdigest() != summary.get("split_sha256"):
        raise ValueError("pilot split digest changed")
    sources, _ = load_fresh_core3_demo_sources(source_path=source, id_path=id_path, selected_ids=splits[split])
    eligible = [key for key, value in sources.items() if has_fresh_turn_boundaries(value)]
    if assignments != make_plan(eligible, split=split, seed=summary["seed"]):
        raise ValueError("pilot allocation differs from frozen source and seed")
    raw_table = table.read_bytes()
    audit_data = json.loads(audit.read_bytes())
    if (raw_table != audited_table.read_bytes() or audit_data.get("passed") is not True
            or audit_data.get("issue_count") != 0):
        raise ValueError("phrase audit provenance mismatch")
    cue_data = json.loads(cues.read_bytes())
    records = prepare_candidates(assignments, table=json.loads(raw_table), cues=cue_data)
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    (out / "items").mkdir(mode=0o700)
    for record in records:
        private_create(out / "items" / f"{record['assignment']['pilot_index']:03d}.json", record)
    counts = Counter(row["status"] for row in records)
    result = {"stage": "pilot_event_plans_only", "split": split, "code_commit": commit,
              "input_plan_sha256": hashlib.sha256((plan / "plan_private.json").read_bytes()).hexdigest(),
              "phrase_table_sha256": hashlib.sha256(raw_table).hexdigest(),
              "cue_map_sha256": hashlib.sha256(cues.read_bytes()).hexdigest(),
              "planned": len(records), "statuses": dict(counts),
              "limits": ["No model calls, assembled histories, judgments or GPU jobs.",
                         "The supplied cue map is a recorded construction choice, not a passed hard check.",
                         "Rejected seeds and sources were not replaced by this planning stage."]}
    private_create(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "ids", "plan", "table", "audited-table", "audit", "cues", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    print(json.dumps(create(source=args.source, ids=args.ids, plan=args.plan, table=args.table,
                            audited_table=args.audited_table, audit=args.audit, cues=args.cues,
                            out=args.out, commit=args.commit), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
