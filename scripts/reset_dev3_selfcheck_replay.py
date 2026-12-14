"""Rebuild the private list selfcheck immediately before each historical update."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from scripts.reset_dev3_reissue import historical_context
from scripts.reset_dev3_versions import historical_partition
from scripts.reset_list_judge_selfcheck import FIXTURE, REPLAY_SHA256, fixture_jobs
from seahaze.reset.private_checkpoints import _directory, _publish, _read, digest


def replay_row(row, item, records):
    if (row["id"] != item["item_id"] or row["operation"] != item["operation"]
            or row["update"] != item["messages"][item["positions"]["update_message_index"]]["content"]):
        raise ValueError("fixture and historical update differ")
    _, context = historical_context(item, records)
    # Preserve the original binary decision. Only the displayed position may change.
    k = context["k"]
    return dict(row, rules=context["rules"], changed=context["changed"], gold_index=k,
                expected=k if row["expected"] else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "manifest", "events", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    items, _ = historical_partition(args.original.read_bytes(), _read(args.manifest))
    by_id = {item["item_id"]: item for item in items}
    records = _read(args.events)
    if set(records) != {job["id"] for job in fixture_jobs()}:
        raise ValueError("expected historical events for exactly the 46 selfcheck items")
    data = json.loads(FIXTURE.read_bytes())
    audit = {}
    for group, rows in data.items():
        counts = Counter()
        for index, row in enumerate(rows):
            updated = replay_row(row, by_id[row["id"]], records[row["id"]])
            counts["missing_target_before"] += updated["rules"][updated["gold_index"] - 1] not in row["rules"]
            counts["rules_corrected"] += updated["rules"] != row["rules"]
            counts["prior_flags_corrected"] += updated["changed"] != row["changed"]
            rows[index] = updated
        audit[group] = dict(counts)
    if digest(data) != REPLAY_SHA256:
        raise ValueError("historical replay differs from the pinned private fixture")
    _directory(args.output.parent)
    if not args.output.exists():
        _publish(args.output, data)
    if _read(args.output) != data:
        raise ValueError("existing fixture differs")
    print(json.dumps({"sha256": digest(data), "groups": audit, "jobs": len(fixture_jobs(args.output))}))


if __name__ == "__main__":
    main()
