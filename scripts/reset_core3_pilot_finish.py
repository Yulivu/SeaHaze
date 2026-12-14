#!/usr/bin/env python3
"""Evaluate a completed pilot without treating it as an accepted dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from scripts.reset_core3_accept import accept_candidate, aggregate
from scripts.reset_core3_pilot_event_run import checked_request
from scripts.reset_core3_pilot_run import verified_records
from scripts.reset_core3_pilot_worker import plan_digest
from scripts.reset_core3_source_preflight import check_ids
from scripts.reset_dev3_retry_worker import atomic_create, event_from_raw
from seahaze.reset.fresh_source import load_fresh_core3_demo_sources

# Rejections attributable to a candidate are recorded; corrupt provenance and
# unexpected failures abort instead of being silently counted as rejections.
CANDIDATE_REJECTIONS = {
    "fresh judge disagreement or rejection",
    "a revoke has a replacement or an unknown vote",
    "unaltered source replies violate the event rules",
    "constructed source replies violate the event rules",
    "T3 revision has an earlier trigger",
    "actual behavior template changed the history",
    "source_reply_T1_triggered_value_missing",
    "source_reply_T2_triggered_value_missing",
    "source_reply_T8_triggered_value_missing",
    "source_reply_T5_language_heuristic_disagreement",
}


def retry_counts(runtime, records):
    """Count durable per-event retries without exposing messages or source text."""
    attempts = Counter()
    for path in sorted((runtime / "event_requests").glob("*.json")):
        parts = path.name[:-5].rsplit(".", 2)
        if len(parts) != 3 or parts[0] not in records or not parts[1].isdigit() or not parts[2].isdigit():
            raise ValueError("event retry filename invalid")
        key, index, attempt = parts[0], int(parts[1]), int(parts[2])
        row = json.loads(path.read_bytes())
        checked_request(records[key], index, attempt, row)
        if attempt != attempts[key, index] + 1:
            raise ValueError("event retry sequence has a gap")
        attempts[key, index] += 1
    counts = {split: Counter() for split in ("demo", "core3")}
    for (key, index), total in attempts.items():
        event = event_from_raw(records[key]["events"][index])
        counts[key.split("-", 1)[0]][f"{event.reset_type.value}:{event.operation.value}"] += total - 1
    return {split: dict(values) for split, values in counts.items()}


def assess(record, qwen, gemma, *, source_messages, acknowledgments, tokenizers, models):
    digest = plan_digest(record)
    if qwen.get("plan_sha256") != digest:
        raise ValueError("Qwen checkpoint provenance mismatch")
    if qwen.get("status") in {"generation_rejected", "plan_rejected", "event_retry_exhausted"}:
        if gemma is not None:
            raise ValueError("unexpected Gemma checkpoint")
        return {"plan_sha256": digest, "status": qwen["status"]}
    if (qwen.get("status") != "qwen_complete" or not isinstance(gemma, dict)
            or gemma.get("plan_sha256") != digest or gemma.get("status") != "gemma_complete"):
        raise ValueError("pilot judging coverage invalid")
    for family, bundle in (("qwen", qwen), ("gemma", gemma)):
        for kind in ("change", "replacement"):
            if bundle[f"{family}_{kind}"].get("model_path_private") != models[family]:
                raise ValueError("pilot judge model mismatch")
    events = [event_from_raw(event) for event in record["events"]]
    try:
        candidate, votes = accept_candidate(source_messages=source_messages, events=events,
            results=qwen["results"], probe=record["probe"], acknowledgments=acknowledgments, tokenizers=tokenizers,
            qwen_change=qwen["qwen_change"], gemma_change=gemma["gemma_change"],
            qwen_replacement=qwen["qwen_replacement"], gemma_replacement=gemma["gemma_replacement"])
    except ValueError as exc:
        if str(exc) not in CANDIDATE_REJECTIONS:
            raise
        return {"plan_sha256": digest, "status": "candidate_rejected", "reason": str(exc)}
    return {"plan_sha256": digest, "status": "candidate_constructed_not_final", "candidate": candidate,
            "revoke_no_replacement": votes}


def finish(*, runtime, source, ids, ack_path, out, commit, tokenizers, reclaim=None):
    if (not re.fullmatch(r"[0-9a-f]{40}", commit) or set(tokenizers) != {"qwen", "gemma"}
            or not all((runtime / f"{family}_complete.json").is_file() for family in ("qwen", "gemma"))):
        raise ValueError("completed pilot, commit and both tokenizers required")
    if any(json.loads((runtime / f"{family}_complete.json").read_bytes()).get("complete") is not True
           for family in ("qwen", "gemma")):
        raise ValueError("pilot completion marker invalid")
    manifest = json.loads((runtime / "manifest_private.json").read_bytes())
    records, splits = verified_records(runtime), check_ids(ids)
    acknowledgments = json.loads(ack_path.read_bytes())
    if (not isinstance(acknowledgments, list) or len(acknowledgments) < 10
            or len(set(acknowledgments)) != len(acknowledgments)):
        raise ValueError("pilot acknowledgment catalog invalid")
    source_messages = {}
    for split in ("demo", "core3"):
        selected = list(dict.fromkeys(row["assignment"]["source_id"] for key, row in records.items()
                                      if key.startswith(f"{split}-")))
        if not set(selected) <= set(splits[split]):
            raise ValueError("pilot source outside frozen split")
        found, rejected = load_fresh_core3_demo_sources(source_path=source, id_path=ids / f"{split}.jsonl",
                                                         selected_ids=selected)
        if rejected or set(found) != set(selected):
            raise ValueError("pilot source is no longer available")
        source_messages.update(found)
    if any(count > 2 for count in Counter(row["assignment"]["source_id"] for row in records.values()).values()):
        raise ValueError("pilot per-source allocation exceeded")
    out.mkdir(mode=0o700, parents=False, exist_ok=True)
    (out / "items").mkdir(mode=0o700, exist_ok=True)
    split_rows = {split: [] for split in ("demo", "core3")}
    retries = retry_counts(runtime, records)
    for key, record in sorted(records.items()):
        qwen = json.loads((runtime / "qwen" / f"{key}.json").read_bytes())
        gemma_path = runtime / "gemma" / f"{key}.json"
        gemma = json.loads(gemma_path.read_bytes()) if gemma_path.exists() else None
        result = assess(record, qwen, gemma, source_messages=source_messages[record["assignment"]["source_id"]],
                        acknowledgments=acknowledgments, tokenizers=tokenizers, models=manifest["models"])
        result["assignment"] = record["assignment"]
        path = out / "items" / f"{key}.json"
        atomic_create(path, result)
        if reclaim is not None:
            atomic_create(reclaim / f"publish_request_pilot_constructed_{key}.json", {"paths": [str(path)]})
        split_rows[key.split("-", 1)[0]].append(result)
    summaries = {}
    for split, rows in split_rows.items():
        accepted = [row for row in rows if row["status"] == "candidate_constructed_not_final"]
        if accepted:
            votes = {key: value for row in accepted for key, value in row["revoke_no_replacement"].items()}
            audit = aggregate([row["candidate"] for row in accepted], acknowledgments=acknowledgments,
                              no_replacement=votes)
        else:
            audit = {"stage": "five_hard_check_component", "passed": False,
                     "final_dataset_accepted": False, "reason": "no constructed candidates"}
        summaries[split] = {"planned": len(rows), "statuses": dict(Counter(row["status"] for row in rows)),
                            "rejection_reasons": dict(Counter(row["reason"] for row in rows if "reason" in row)),
                            "event_retries_by_type_operation": retries[split],
                            "constructed_items_by_type_operation": dict(Counter(
                                f"{row['assignment']['reset_type']}:{row['assignment']['operation']}"
                                for row in accepted if "reset_type" in row["assignment"]
                                and "operation" in row["assignment"])),
                            "five_hard_checks": audit}
    summary = {"stage": "pilot_automatic_checks_not_final_dataset", "code_commit": commit,
               "runtime_manifest_sha256": hashlib.sha256((runtime / "manifest_private.json").read_bytes()).hexdigest(),
               "ack_catalog_sha256": hashlib.sha256(ack_path.read_bytes()).hexdigest(), "splits": summaries,
               "limits": ["Pilot only, not final core/demo acceptance or a formal experiment queue.",
                          "Final quotas, source-wide history limit, uniqueness and independent review remain open.",
                          "Sealed identifiers were not read; their earlier independent audit remains separate."]}
    atomic_create(out / "summary.json", summary)
    if reclaim is not None:
        atomic_create(reclaim / "publish_request_pilot_hard_checks.json", {"paths": [str(out / "summary.json")]})
    return summary


def main():
    parser = argparse.ArgumentParser()
    for name in ("runtime", "source", "ids", "ack-path", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reclaim", type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    manifest = json.loads((args.runtime / "manifest_private.json").read_bytes())
    from transformers import AutoTokenizer
    tokenizers = {family: AutoTokenizer.from_pretrained(path, local_files_only=True)
                  for family, path in manifest["models"].items()}
    result = finish(runtime=args.runtime, source=args.source, ids=args.ids, ack_path=args.ack_path, out=args.out,
                    commit=args.commit, tokenizers=tokenizers, reclaim=args.reclaim)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
