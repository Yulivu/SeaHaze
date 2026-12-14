"""CPU-only core3 history construction diagnostic; never outputs usable items."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts.reset_core3_construction import construct_history, strict_events
from seahaze.reset.design import P7_ALLOWED_OPERATIONS
from seahaze.reset.fresh_batch import prepare_fresh_batch
from seahaze.reset.fresh_source import _messages
from seahaze.reset.types import Ambiguity, Operation

ACKS = [f"Acknowledged number {i}." for i in range(10)]


def load_sources(source_path, id_path):
    # The previously prepared core3 ID manifest is used only for indexing. This
    # diagnostic does not re-verify source/split digests or open other splits.
    ids = [json.loads(line) for line in id_path.read_text().splitlines()]
    wanted = {int(value.split("|")[1]): value for value in ids}
    if len(wanted) != len(ids):
        raise ValueError("duplicate source indices")
    sources, rejected = {}, Counter()
    with source_path.open("r") as stream:
        for index, line in enumerate(stream):
            if index not in wanted:
                continue
            try:
                sources[wanted[index]] = _messages(json.loads(line))
            except (ValueError, TypeError, KeyError):
                rejected["invalid_or_unresolved_source"] += 1
    if len(sources) + sum(rejected.values()) != len(ids):
        raise ValueError("source coverage mismatch")
    return sources, dict(rejected)


def placeholder_results(events):
    results = {}
    for event in events:
        if event.operation not in {Operation.REVISE, Operation.REVOKE, Operation.MENTION}:
            continue
        text = (f"XZXQ {event.new_value}" if event.operation == Operation.REVISE
                else "Regarding earlier behavior, it still applies." if event.operation == Operation.MENTION
                else "XZXQ")
        results[event.setting_id] = {"success": True,
                                     "source": "deterministic_l0" if event.ambiguity == Ambiguity.L0 else "model",
                                     "text_private": text, "thinking_disabled": True, "attempt_count": 1}
    return results


def run(sources, phrase_table, *, seed=20261212):
    rng = random.Random(seed)
    output = {}
    cells = sorted((kind, op) for kind, ops in P7_ALLOWED_OPERATIONS.items() for op in ops)
    for kind, op in cells:
        counts, coverage, by_r = Counter(), Counter(), {str(r): Counter() for r in (1, 4, 8)}
        for index, (source_id, source) in enumerate(sorted(sources.items())):
            r = rng.choices((1, 4, 8), weights=(0.60, 0.25, 0.15), k=1)[0]
            assignment = {"source_id": source_id, "reset_type": kind, "operation": op, "r_count": r,
                          "event_seed": rng.getrandbits(64), "pilot_index": index}
            candidates, rejected = prepare_fresh_batch([assignment], phrase_table=phrase_table, index_limit=None)
            if rejected:
                reason = "event_plan_rejected"
            else:
                candidate = candidates[0]
                events = candidate["events"]
                cues = {event.setting_id: "earlier behavior" for event in events
                        if event.operation == Operation.MENTION}
                try:
                    events = strict_events(events, cues)
                    row = construct_history(source_messages=source, events=events,
                                            event_results=placeholder_results(events), probe=candidate["probe"],
                                            acknowledgments=ACKS)
                except ValueError as exc:
                    reason = str(exc)
                else:
                    reason = "history_constructed"
                    coverage.update(row["source_reply_audit"]["coverage"])
            counts[reason] += 1
            by_r[str(r)][reason] += 1
        output[f"{kind}:{op}"] = {"attempts": len(sources), "passed": counts.pop("history_constructed", 0),
                                   "reasons": dict(counts.most_common()),
                                   "by_r": {r: dict(c) for r, c in by_r.items()},
                                   "passed_source_audit_coverage": dict(coverage)}
    return {"seed": seed, "source_count": len(sources), "cells": output,
            "limitations": ["Synthetic update placeholders, not generated or semantically valid texts.",
                            "Source checks are incomplete; T5 is a heuristic and trigger paraphrases are unknown.",
                            "No actual tokenizer/template, model, semantic judge or quota validation.",
                            "One event seed and one sampled R per source/cell; not additive across cells."]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    sources, rejected = load_sources(args.source, args.ids)
    result = run(sources, json.loads(args.table.read_bytes()))
    result["source_rejected"] = rejected
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
