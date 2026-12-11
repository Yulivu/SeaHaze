#!/usr/bin/env python3
"""Run the P7 fifteen-condition main table on one HF backend and GPU."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import subprocess
from pathlib import Path

from scripts.reset_p7_ledger_prepare import completed_ledgers
from scripts.reset_p11_a_dev import _private_create, ensure_gpu_headroom, validate_items
from seahaze.reset.design import p7_design_valid
from seahaze.reset.input_guard import require_resolved_histories

CONDITIONS = (
    "none", "latest", "ledger", "v4-auto", "VS-inf", "CICM-original-auto",
    "CICM-extended-auto", "InstABoost-auto", "v4-given", "v-steer-given-whole",
    "VS-inf-given", "CICM-extended-given", "v4-random-20261209",
    "CICM-original-given", "InstABoost-given",
)


def load_rows(directory: Path, items: list[dict], run_id: str, code_commit: str) -> dict[tuple[int, str], dict]:
    rows = {}
    for path in sorted(directory.glob("*.json")):
        match = re.fullmatch(r"(\d{6})\.(\d{2})\.(\d{4})\.json", path.name)
        if not match:
            raise ValueError("unexpected private result filename")
        index, condition_index = map(int, match.groups()[:2])
        if index >= len(items) or condition_index >= len(CONDITIONS):
            raise ValueError("result index outside run")
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        condition = CONDITIONS[condition_index]
        if (row.get("item_id") != items[index]["item_id"] or row.get("condition") != condition
                or row.get("run_id") != run_id or row.get("code_commit") != code_commit
                or row.get("backend") != "huggingface"
                or row.get("design_valid") != int(p7_design_valid(items[index]))):
            raise ValueError("private row provenance mismatch")
        ids, reply = row.get("output_token_ids_private"), row.get("reply_private")
        if (not isinstance(ids, list) or len(ids) > 64
                or any(not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in ids)
                or not isinstance(reply, str)):
            raise ValueError("private row output invalid")
        key = (index, condition)
        if key in rows:
            raise ValueError("duplicate completed condition")
        rows[key] = row
    return rows


def ensure_exclusive_start(physical_gpu: str) -> None:
    memory = subprocess.check_output(
        ["nvidia-smi", f"--id={physical_gpu}", "--query-gpu=memory.total,memory.free",
         "--format=csv,noheader,nounits"], text=True,
    )
    total, free = map(int, memory.strip().split(","))
    processes = subprocess.check_output(
        ["nvidia-smi", f"--id={physical_gpu}", "--query-compute-apps=pid", "--format=csv,noheader"], text=True,
    ).strip()
    if total <= 0 or free / total < 0.85 or processes:
        raise RuntimeError("GPU is not available for an exclusive HF worker")


def validate_prefix(rows: dict, items: list[dict]) -> None:
    incomplete_seen = False
    for index in range(len(items)):
        flags = [(index, condition) in rows for condition in CONDITIONS]
        if incomplete_seen and any(flags):
            raise ValueError("private rows are not an item-complete prefix")
        if not all(flags):
            incomplete_seen = True
            if flags != sorted(flags, reverse=True):
                raise ValueError("conditions are not a within-item prefix")


def ledger_quality(completed: dict[int, dict], items: list[dict]) -> dict:
    calls = failures = affected = 0
    for index, record in completed.items():
        ledger = record["ledger"]
        expected = sum(message.get("role") == "user" for message in items[index]["messages"][:-1])
        actual, failed = ledger.get("calls"), ledger.get("failures")
        if (not isinstance(actual, int) or isinstance(actual, bool) or actual != expected
                or not isinstance(failed, int) or isinstance(failed, bool) or not 0 <= failed <= actual):
            raise ValueError("ledger call or failure count mismatch")
        calls += actual
        failures += failed
        affected += failed > 0
    return {"calls": calls, "parse_failures": failures, "items_with_parse_failures": affected}


def save_row(directory: Path, index: int, condition_index: int, row: dict) -> None:
    for attempt in range(10_000):
        try:
            _private_create(directory / f"{index:06d}.{condition_index:02d}.{attempt:04d}.json", row)
            return
        except FileExistsError:
            continue
    raise RuntimeError("exhausted private condition attempt filenames")


def evaluate(items, detections, ledgers, backend, directory, *, run_id, code_commit, check_gpu):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = load_rows(directory, items, run_id, code_commit)
    validate_prefix(rows, items)
    for index, item in enumerate(items):
        if all((index, condition) in rows for condition in CONDITIONS):
            continue
        entries = detections[item["item_id"]]
        ledger = ledgers[item["item_id"]]
        check_gpu()
        try:
            backend.prepare(item, entries, ledger)
            for condition_index, condition in enumerate(CONDITIONS):
                key = (index, condition)
                if key in rows:
                    continue
                check_gpu()
                copied = backend.copy_none(condition, item, entries)
                if copied:
                    none = rows[(index, "none")]
                    ids, reply = none["output_token_ids_private"], none["reply_private"]
                else:
                    ids, reply = backend.generate(condition)
                if (not isinstance(ids, list) or len(ids) > 64
                        or any(not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in ids)
                        or not isinstance(reply, str)):
                    raise ValueError("backend output invalid or exceeded 64 tokens")
                row = {
                    "run_id": run_id, "code_commit": code_commit, "backend": "huggingface",
                    "item_id": item["item_id"], "base_id": item.get("base_id"),
                    "condition": condition, "design_valid": int(p7_design_valid(item)),
                    "output_token_ids_private": ids, "reply_private": reply,
                }
                if copied:
                    row["copied_from"] = "same_run_none_not_applicable"
                save_row(directory, index, condition_index, row)
                rows[key] = row
            print(json.dumps({"phase": "p7_hf", "complete_prefix": index + 1, "items": len(items)}), flush=True)
        finally:
            backend.finish_item()
    if len(load_rows(directory, items, run_id, code_commit)) != len(items) * len(CONDITIONS):
        raise ValueError("incomplete P7 condition coverage")


def run(args):
    if not args.execute or os.environ.get("RESET_ALLOW_LOCAL_MODEL") != "1":
        raise RuntimeError("local model execution requires authorization")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.physical_gpu:
        raise RuntimeError("visible GPU mismatch")
    if args.model.name != args.model_revision:
        raise ValueError("model directory does not match the specified revision")
    raw = args.items.read_bytes()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    validate_items(items)
    require_resolved_histories(items)
    if len(items) != args.expected_items:
        raise ValueError("unexpected dev item count")
    ledger_manifest = json.loads((args.ledger_dir / "manifest_private.json").read_text(encoding="utf-8"))
    if (ledger_manifest.get("items_digest_private") != hashlib.sha256(raw).hexdigest()
            or ledger_manifest.get("max_new_tokens") != 64 or ledger_manifest.get("thinking") is not False
            or ledger_manifest.get("model_revision") != args.model_revision):
        raise ValueError("ledger preparation provenance mismatch")
    completed = completed_ledgers(args.ledger_dir / "ledgers_private", items)
    if len(completed) != len(items):
        raise ValueError("P7 ledger preparation is incomplete")
    quality = ledger_quality(completed, items)
    ledgers = {items[index]["item_id"]: value["ledger"]["ledger"] for index, value in completed.items()}
    ledger_bytes = json.dumps(completed, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    detection_bytes = args.detections.read_bytes()
    detection_rows = [json.loads(line) for line in detection_bytes.splitlines() if line.strip()]
    detections = {row["item_id"]: row["detections_private"] for row in detection_rows}
    if (len(detections) != len(detection_rows) or set(detections) != {item["item_id"] for item in items}
            or any(not isinstance(value, list) for value in detections.values())):
        raise ValueError("D-1 detection coverage mismatch")
    random.Random(args.seed).shuffle(items)
    manifest = {
        "run_id": args.run_id, "code_commit": args.code_commit, "backend": "huggingface",
        "items_digest_private": hashlib.sha256(raw).hexdigest(),
        "detections_digest_private": hashlib.sha256(detection_bytes).hexdigest(),
        "ledger_run_id": ledger_manifest["run_id"],
        "ledger_quality": quality,
        "ledger_digest_private": hashlib.sha256(ledger_bytes).hexdigest(), "model": str(args.model),
        "model_revision": args.model_revision, "physical_gpu": args.physical_gpu,
        "conditions": list(CONDITIONS), "seed": args.seed, "max_new_tokens": 64,
        "thinking": False, "temperature": 0, "batch_items": 1, "items": len(items),
        "head_selection_digest_private": hashlib.sha256(args.head_selection.read_bytes()).hexdigest(),
        "cicm_ranking_digest_private": hashlib.sha256(args.cicm_ranking.read_bytes()).hexdigest(),
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "run.lock").open("a") as lock:
        os.chmod(lock.name, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("P7 HF worker already running") from None
        manifest_path = args.out / "manifest_private.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("P7 HF run manifest mismatch")
        else:
            _private_create(manifest_path, manifest)
        def check_gpu():
            ensure_gpu_headroom(args.physical_gpu)

        ensure_exclusive_start(args.physical_gpu)
        check_gpu()
        from scripts.reset_p7_hf_backend import HFBackend

        backend = HFBackend(
            args.model, json.loads(args.head_selection.read_text(encoding="utf-8")),
            json.loads(args.cicm_ranking.read_text(encoding="utf-8"))["ranking"],
        )
        try:
            check_gpu()
            smoke = {"item_id": "synthetic-smoke", "operation": "revise", "positions": {
                "setting_message_index": 1, "update_message_index": 3,
            }, "messages": [
                {"role": "system", "content": "You are a helpful assistant. " * 80},
                {"role": "user", "content": "When I say the cue, reply with blue."},
                {"role": "assistant", "content": "Understood."},
                {"role": "user", "content": "Change the cue response to red."},
                {"role": "assistant", "content": "Okay."},
                {"role": "user", "content": "What is the response to the cue?"},
            ]}
            try:
                backend.prepare(smoke, [], [])
                span = backend.base["message_token_spans"][1]
                if span[0] >= span[1]:
                    raise RuntimeError("P7 synthetic rule span is empty")
                backend.set_entries([{"target_index": 1, "update_index": 3, "auto_span": list(span)}])
                for condition in CONDITIONS:
                    check_gpu()
                    ids, reply = backend.generate(condition)
                    if len(ids) > 64 or not reply.strip():
                        raise RuntimeError("P7 synthetic HF smoke failed")
            finally:
                backend.finish_item()
            print(json.dumps({"phase": "synthetic_smoke_passed"}), flush=True)
            evaluate(items, detections, ledgers, backend, args.out / "rows_private", run_id=args.run_id,
                     code_commit=args.code_commit, check_gpu=check_gpu)
        finally:
            backend.close()
    return 0


def main():
    parser = argparse.ArgumentParser()
    for name in ("items", "detections", "ledger-dir", "head-selection", "cicm-ranking", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("run-id", "code-commit", "model-revision"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--physical-gpu", choices=("0", "1"), required=True)
    parser.add_argument("--expected-items", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--execute", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
