#!/usr/bin/env python3
"""Privately sample the first semantic pass; do not claim final acceptance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import secrets
from dataclasses import asdict
from pathlib import Path

from scripts.reset_fresh_judgment_summary import merge
from scripts.reset_fresh_strict_source_gate import exact_template
from seahaze.reset.api import add_latest_instruction
from seahaze.reset.construction import EventPlan
from seahaze.reset.fresh_assembly import _CHANGED, assemble_fresh_history
from seahaze.reset.fresh_source import load_fresh_dev3_sources
from seahaze.reset.fresh_template import render_checked_fresh_prompt
from seahaze.reset.types import Ambiguity, Operation, ResetType


def choose(merged, seed):
    entries = [row for row in merged["entries_private"] if row["category"] == "semantic_pass_only"]
    if len(entries) < 20 or len({r["assignment"]["pilot_index"] for r in entries}) != len(entries):
        raise ValueError("not enough unique semantic-pass candidates")
    return random.Random(seed).sample(entries, 20)


def build_rows(chosen, generation, sources, tokenizers):
    rows = []
    for entry in chosen:
        batch = entry["batch_index"]
        candidates = json.loads((generation / f"batch_{batch:03d}_intent_private.json").read_bytes())["candidates"]
        outputs = json.loads((generation / f"batch_{batch:03d}_results_private.json").read_bytes())["event_results"]
        matches = [candidate for candidate in candidates if candidate["assignment"] == entry["assignment"]]
        if len(matches) != 1:
            raise ValueError("sample assignment mismatch")
        candidate = matches[0]
        events = [EventPlan(**{**event, "reset_type": ResetType(event["reset_type"]),
                               "operation": Operation(event["operation"]),
                               "ambiguity": Ambiguity(event["ambiguity"])}) for event in candidate["events"]]
        results = {event.setting_id: outputs[event.setting_id] for event in events if event.operation in _CHANGED}
        source = sources.get(candidate["assignment"]["source_id"])
        row = {"assignment": candidate["assignment"], "events": [asdict(event) for event in events],
               "event_results": results, "probe": candidate["probe"], "semantic_pass": True,
               "template_verified": False, "final_acceptance": False}
        if source is None:
            row["construction_status"] = "source_unavailable"
        else:
            args = {"source_messages": source, "events": events, "event_results": results,
                    "probe": candidate["probe"]}
            try:
                assembled = assemble_fresh_history(**args)
                row["assembled"] = assembled
                for tokenizer in tokenizers.values():
                    render_checked_fresh_prompt(tokenizer=tokenizer, assembled=assembled, **args)
                    for messages in (assembled["messages"], add_latest_instruction(assembled["messages"])):
                        if not exact_template(tokenizer, messages):
                            raise ValueError("fresh behavior template changed message content")
                row["template_verified"] = True
                row["construction_status"] = "rendered_two_templates"
            except ValueError:
                row["construction_status"] = "construction_or_template_failed"
                row["source_messages"] = source
        rows.append(row)
    return rows


def write_sample(*, generation, qwen, gemma, source, ids, out, tokenizers, seed):
    if out.exists() or not out.parent.is_dir() or set(tokenizers) != {"qwen", "gemma"}:
        raise ValueError("sample output or tokenizers invalid")
    merged = merge(generation, qwen, gemma)
    chosen = choose(merged, seed)
    selected = [entry["assignment"]["source_id"] for entry in chosen]
    sources, rejected = load_fresh_dev3_sources(source_path=source, id_path=ids, selected_ids=selected)
    rows = build_rows(chosen, generation, sources, tokenizers)
    summary_digest = hashlib.sha256((generation / "summary_private.json").read_bytes()).hexdigest()
    sections = ["# dev3 私有样题：仅语义通过，非最终验收\n",
                "随机抽取 20 项；真值、配额和模型回复检查尚未完成。逐项状态见下。\n",
                "```json\n" + json.dumps({"sample_seed_private": seed, "sample_size": len(rows),
                    "generation_summary_sha256": summary_digest,
                    "source_rejected": len(rejected)}, ensure_ascii=False, indent=2) + "\n```\n"]
    for index, row in enumerate(rows, 1):
        sections.append(f"## 样题 {index}\n\n```json\n" + json.dumps(row, ensure_ascii=False, indent=2) + "\n```\n")
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write("\n".join(sections))
        handle.flush()
        os.fsync(handle.fileno())
    return {"sample_size": len(rows), "two_templates_passed": sum(row["template_verified"] for row in rows),
            "construction_or_template_failed": sum(not row["template_verified"] for row in rows)}


def main():
    parser = argparse.ArgumentParser()
    for name in ("generation", "qwen", "gemma", "source", "ids", "out", "qwen-model", "gemma-model"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    from transformers import AutoTokenizer

    tokenizers = {family: AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
                  for family, path in (("qwen", args.qwen_model), ("gemma", args.gemma_model))}
    result = write_sample(generation=args.generation, qwen=args.qwen, gemma=args.gemma,
                          source=args.source, ids=args.ids, out=args.out, tokenizers=tokenizers,
                          seed=secrets.randbits(128))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
