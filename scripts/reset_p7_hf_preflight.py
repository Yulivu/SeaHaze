#!/usr/bin/env python3
"""CPU-only token-position preflight for the saved P7 dev D-1 detections."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.reset_p11_a_dev import _private_create, validate_items
from seahaze.reset.hf_p7_preflight import validate_detection_spans


def preflight(items, detection_rows, tokenizer, prepare):
    validate_items(items)
    detections = {row["item_id"]: row.get("detections_private") for row in detection_rows}
    if (len(detections) != len(detection_rows) or set(detections) != {row["item_id"] for row in items}
            or any(not isinstance(entries, list) for entries in detections.values())):
        raise ValueError("D-1 detection coverage mismatch")
    failures = Counter()
    entries_count = 0
    for item in items:
        entries = detections[item["item_id"]]
        entries_count += len(entries)
        try:
            prepared = prepare(tokenizer, item["messages"], target_index=None, preserve_thinking=False)
        except Exception:
            failures["render_failed"] += 1
            continue
        try:
            validate_detection_spans(prepared, entries)
        except ValueError as error:
            # Validation raises only fixed category codes; never print item data.
            failures[str(error)] += 1
    return {"items": len(items), "detections": entries_count, "failing_items": sum(failures.values()),
            "failure_categories": dict(sorted(failures.items())), "pass": not failures}


def run(args):
    from transformers import AutoTokenizer

    from scripts.s17_target_interventions import _prepare_messages

    raw = args.items.read_bytes()
    detections_raw = args.detections.read_bytes()
    manifest = json.loads((args.ledger_dir / "manifest_private.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(raw).hexdigest()
    if (manifest.get("items_digest_private") != digest or manifest.get("model_revision") != args.model_revision
            or args.model.name != args.model_revision):
        raise ValueError("P7 ledger input or model mismatch")
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    rows = [json.loads(line) for line in detections_raw.splitlines() if line.strip()]
    if len(items) != args.expected_items or len(items) != manifest.get("items"):
        raise ValueError("unexpected P7 input count")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    report = preflight(items, rows, tokenizer, _prepare_messages)
    report.update({"stage": "p7_hf_detection_preflight", "code_commit": args.code_commit,
                   "model_revision": args.model_revision, "items_digest_private": digest,
                   "detections_digest_private": hashlib.sha256(detections_raw).hexdigest(),
                   "note": "Span containment is necessary, not proof of original detector provenance."})
    args.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    _private_create(args.out, report)
    visible = ("items", "detections", "failing_items", "failure_categories", "pass")
    print(json.dumps({key: report[key] for key in visible}))
    return 0 if report["pass"] else 1


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "detections", "ledger-dir", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--expected-items", type=int, default=489)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
