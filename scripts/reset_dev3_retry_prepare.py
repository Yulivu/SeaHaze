#!/usr/bin/env python3
"""Create append-only retry journals from the fresh dev3 checkpoints only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from scripts.reset_dev3_retry_journal import append
from scripts.reset_fresh_generate_stage import private_write
from scripts.reset_fresh_judgment_summary import merge
from seahaze.reset.fresh_batch import prepare_fresh_batch
from seahaze.reset.fresh_event_retry import restore_initial


def item_id(assignment):
    return f"freshfull|{assignment['pilot_index']}|{assignment['event_seed']:016x}"


def prepare(*, previous, accepted, table, out, commit):
    if out.exists():
        raise FileExistsError("retry output already exists")
    generation = previous / "run"
    qwen_dir, gemma_dir = previous / "run_qwen", previous / "run_gemma"
    merged = merge(generation, qwen_dir, gemma_dir)
    raw = (accepted / "items_private.jsonl").read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len({item["item_id"] for item in items}) != len(items):
        raise ValueError("accepted item identities are duplicated")
    accepted_ids = {item["item_id"] for item in items}
    summary = json.loads((accepted / "summary_private.json").read_bytes())
    if summary.get("accepted") != len(items) or summary.get("uniqueness_status") != "unknown":
        raise ValueError("accepted input provenance invalid")
    manifest = json.loads((generation / "manifest_private.json").read_bytes())
    plan = json.loads((previous / "plan_verified" / "plan_private.json").read_bytes())
    targets = json.loads((previous / "plan_verified" / "READY_private.json").read_bytes())["cell_targets"]
    batches = (manifest["candidates"] + manifest["batch_size"] - 1) // manifest["batch_size"]
    records = []
    seen_accepted = set()
    for batch in range(batches):
        candidates = json.loads((generation / f"batch_{batch:03d}_intent_private.json").read_bytes())["candidates"]
        results = json.loads((generation / f"batch_{batch:03d}_results_private.json").read_bytes())["event_results"]
        votes = [json.loads((folder / f"batch_{batch:03d}_votes_private.json").read_bytes())["votes_private"]
                 for folder in (qwen_dir, gemma_dir)]
        for candidate in candidates:
            key = item_id(candidate["assignment"])
            if key in accepted_ids:
                seen_accepted.add(key)
                continue
            events = candidate["events"]
            ids = {event["setting_id"] for event in events if event["operation"] in {"revise", "revoke", "mention"}}
            recorded = {event_id: results[event_id] for event_id in ids}
            state = restore_initial(source_id=candidate["assignment"]["source_id"], events=events, results=recorded,
                                    qwen={key: value for key, value in votes[0].items() if key in ids},
                                    gemma={key: value for key, value in votes[1].items() if key in ids})
            records.append((candidate, state))
    if seen_accepted != accepted_ids or merged["items"] != manifest["candidates"]:
        raise ValueError("accepted items do not match fresh generation")
    # An initial event-plan failure never produced any event; give it a fresh seed.
    from dataclasses import asdict

    for rejection in manifest["plan_rejected"]:
        assignment = rejection["assignment"]
        for attempt in range(10):
            digest = hashlib.sha256(f"{commit}:{assignment['event_seed']}:{attempt}".encode()).digest()
            new = {**assignment, "event_seed": int.from_bytes(digest[:8], "big")}
            candidates, rejected = prepare_fresh_batch([new], phrase_table=json.loads(table.read_bytes()),
                                                        index_limit=None, allow_source_reuse=True)
            if candidates and not rejected:
                candidate = candidates[0]
                events = [asdict(event) for event in candidate["events"]]
                candidate = {**candidate, "events": events}
                # These are not previous attempts; mark every changed event unstarted.
                from seahaze.reset.fresh_event_retry import new_state

                records.append((candidate, new_state(source_id=new["source_id"], events=events)))
                break
        else:
            raise ValueError("new fresh event plan could not be constructed")
    os.umask(0o077)
    out.mkdir(mode=0o700)
    (out / "candidates").mkdir(mode=0o700)
    (out / "requests").mkdir(mode=0o700)
    (out / "votes").mkdir(mode=0o700)
    (out / "items").mkdir(mode=0o700)
    for number, (candidate, state) in enumerate(records):
        folder = out / "candidates" / f"{number:06d}"
        folder.mkdir(mode=0o700)
        private_write(folder / "candidate_private.json", candidate)
        append(folder / "journal", {"state": state, "tried_sources": [state["source_id"]], "status": "active"})
    sources = sorted({row["source_id"] for row in plan["assignments"]})
    private_write(out / "manifest_private.json", {"stage": "dev3_event_retry", "code_commit": commit,
                  "input_digest_private": hashlib.sha256(raw).hexdigest(), "accepted_items": len(items),
                  "candidates": len(records), "target_total": len(plan["assignments"]), "cell_targets": targets,
                  "source_ids_private": sources, "accepted_input_private": str(accepted)})
    return {"accepted_items": len(items), "retry_candidates": len(records), "target": len(plan["assignments"])}


def main():
    parser = argparse.ArgumentParser()
    for name in ("previous", "accepted", "table", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(previous=args.previous, accepted=args.accepted, table=args.table,
                             out=args.out, commit=args.commit)), flush=True)


if __name__ == "__main__":
    main()
