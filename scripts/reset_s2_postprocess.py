#!/usr/bin/env python3
"""Link C records to prior A settings and emit S2 aggregates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from seahaze.reset.mining import (
    aggregate_classifications,
    link_changes_to_settings,
    recommend_type_weights,
    synthetic_review_sample,
)
from seahaze.reset.types import Ambiguity, ClassificationRecord


def run(args) -> int:
    records = []
    for path in sorted(args.chunks.glob("chunk-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["error_type"] is not None:
                continue
            value = row["record"]
            records.append(
                ClassificationRecord(
                    item_id=value["item_id"],
                    base_id=value["base_id"],
                    category=value["category"],
                    subtype=value.get("subtype"),
                    change_kind=value.get("change_kind"),
                    ambiguity=Ambiguity(value["ambiguity"]) if value.get("ambiguity") else None,
                    summary_synthetic=value.get("summary_synthetic"),
                    previous_setting_position=value.get("previous_setting_position"),
                    current_message_position=value.get("current_message_position"),
                )
            )
    linked, link_summary = link_changes_to_settings(records)
    aggregate = aggregate_classifications(linked)
    aggregate.update(link_summary)
    aggregate["type_weights"] = recommend_type_weights(aggregate["a_subtypes"])
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.out / "s2_classified_linked_private.jsonl").open("w", encoding="utf-8") as handle:
        os.chmod(handle.name, 0o600)
        for record in linked:
            row = {
                **record.__dict__,
                "ambiguity": record.ambiguity.value if record.ambiguity else None,
            }
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    review = synthetic_review_sample(linked, limit=100, seed=20261207)
    (args.out / "s2_review_sample_private.json").write_text(
        json.dumps(review, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "s2_distribution_metrics.json").write_text(
        json.dumps(aggregate, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(aggregate, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
