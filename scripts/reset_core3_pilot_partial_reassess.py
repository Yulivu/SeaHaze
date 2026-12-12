#!/usr/bin/env python3
"""Reassess only pilot sources recoverable from source-preserving old outputs.

No PIPPA source file or sealed split is opened. This is a partial diagnostic,
not a final dataset, an independent source audit, or a replacement for P2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from scripts.reset_core3_accept import aggregate
from scripts.reset_core3_pilot_finish import assess
from scripts.reset_core3_pilot_run import verified_records
from scripts.reset_core3_pilot_worker import plan_digest
from scripts.reset_core3_source_preflight import check_ids
from scripts.reset_dev3_retry_worker import atomic_create


def recover_sources(records, previous):
    sources = {}
    for key, row in previous.items():
        if row.get("plan_sha256") != plan_digest(records[key]) or row.get("assignment") != records[key]["assignment"]:
            raise ValueError("old pilot record or plan differs")
        if row.get("status") != "candidate_constructed_not_final":
            continue
        assembled = row["candidate"]["assembled"]
        indices, messages = assembled["source_message_indices"], assembled["messages"]
        if (not isinstance(indices, list) or not indices or len(set(indices)) != len(indices)
                or indices != sorted(indices) or any(type(i) is not int or not 0 <= i < len(messages) - 1 for i in indices)):
            raise ValueError("invalid old source indices")
        source = [messages[i] for i in indices]
        source_id = records[key]["assignment"]["source_id"]
        if source_id in sources and sources[source_id] != source:
            raise ValueError("old constructed siblings disagree about their source")
        sources[source_id] = source
    return sources


def run(runtime, previous_dir, ids, ack_path, output, reclaim, commit, tokenizers):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("full reassessment code commit required")
    records, splits = verified_records(runtime), check_ids(ids)
    manifest = json.loads((runtime / "manifest_private.json").read_bytes())
    old_summary = json.loads((previous_dir / "summary.json").read_bytes())
    if not old_summary.get("code_commit", "").startswith("d552156"):
        raise ValueError("old source-preserving pilot implementation not established")
    ack_raw = ack_path.read_bytes()
    if hashlib.sha256(ack_raw).hexdigest() != old_summary["ack_catalog_sha256"]:
        raise ValueError("pilot acknowledgment catalog changed")
    if hashlib.sha256((runtime / "manifest_private.json").read_bytes()).hexdigest() != old_summary["runtime_manifest_sha256"]:
        raise ValueError("pilot runtime manifest changed")
    previous = {key: json.loads((previous_dir / "items" / f"{key}.json").read_bytes()) for key in records}
    sources = recover_sources(records, previous)
    for key, record in records.items():
        if record["assignment"]["source_id"] not in splits[key.split("-", 1)[0]]:
            raise ValueError("old pilot source outside nonsealed split")
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    (output / "items").mkdir(mode=0o700)
    catalog, all_results = json.loads(ack_raw), {"demo": [], "core3": []}
    for key, record in sorted(records.items()):
        qwen = json.loads((runtime / "qwen" / f"{key}.json").read_bytes())
        gemma_file = runtime / "gemma" / f"{key}.json"
        gemma = json.loads(gemma_file.read_bytes()) if gemma_file.exists() else None
        if qwen.get("plan_sha256") != plan_digest(record):
            raise ValueError("Qwen pilot plan changed")
        if qwen.get("status") == "qwen_complete" and (not isinstance(gemma, dict)
                or gemma.get("plan_sha256") != plan_digest(record) or gemma.get("status") != "gemma_complete"):
            raise ValueError("completed pilot Gemma checkpoint missing or changed")
        source = sources.get(record["assignment"]["source_id"])
        if qwen.get("status") in {"generation_rejected", "plan_rejected", "event_retry_exhausted"}:
            result = assess(record, qwen, gemma, source_messages=None, acknowledgments=catalog,
                            tokenizers=tokenizers, models=manifest["models"])
        elif source is None:
            result = {"plan_sha256": plan_digest(record), "status": "source_not_preserved"}
        else:
            result = assess(record, qwen, gemma, source_messages=source, acknowledgments=catalog,
                            tokenizers=tokenizers, models=manifest["models"])
        result["assignment"] = record["assignment"]
        result["old_result_sha256"] = hashlib.sha256((previous_dir / "items" / f"{key}.json").read_bytes()).hexdigest()
        path = output / "items" / f"{key}.json"
        atomic_create(path, result)
        atomic_create(reclaim / f"publish_request_pilot_v2_partial_{key}.json", {"paths": [str(path)]})
        all_results[key.split("-", 1)[0]].append(result)
    summary = {"stage": "partial_pilot_reassessment_not_final", "code_commit": commit,
               "old_summary_sha256": hashlib.sha256((previous_dir / "summary.json").read_bytes()).hexdigest(),
               "source_method": "Recovered only from d552156 constructed source-preserving histories; no source file read.",
               "limitations": ["Partial, not independent source verification or final core3/demo acceptance.",
                               "Missing-source candidates cannot be reassessed; exhausted events are not successes.",
                               "Quotas, uniqueness, source limits and independent review remain open."], "splits": {}}
    for split, rows in all_results.items():
        accepted = [row for row in rows if row["status"] == "candidate_constructed_not_final"]
        votes = {key: value for row in accepted for key, value in row["revoke_no_replacement"].items()}
        audit = aggregate([row["candidate"] for row in accepted], acknowledgments=catalog, no_replacement=votes) if accepted else None
        summary["splits"][split] = {"planned": len(rows), "statuses": dict(Counter(row["status"] for row in rows)),
            "rejection_reasons": dict(Counter(row["reason"] for row in rows if "reason" in row)),
            "partial_five_hard_checks": audit}
    atomic_create(output / "summary.json", summary)
    atomic_create(reclaim / "publish_request_pilot_v2_partial_summary.json", {"paths": [str(output / "summary.json")]})
    return summary


def main():
    parser = argparse.ArgumentParser()
    for name in ("runtime", "previous-dir", "ids", "ack-path", "output", "reclaim"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    manifest = json.loads((args.runtime / "manifest_private.json").read_bytes())
    tokenizers = {family: AutoTokenizer.from_pretrained(path, local_files_only=True)
                  for family, path in manifest["models"].items()}
    print(json.dumps(run(args.runtime, args.previous_dir, args.ids, args.ack_path, args.output,
                         args.reclaim, args.commit, tokenizers), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
