"""Recompute the historical 129-item subset from saved replies, without judges."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from seahaze.reset.checks import score_reply
from seahaze.reset.evaluation import setting_spec_from_dict
from seahaze.reset.metrics import bootstrap_mean_ci
from seahaze.reset.pointer_check import acceptance_failure, type_failure


def load_rows(directories):
    rows = {}
    for directory in directories:
        for path in sorted(directory.glob("*.json")):
            row = json.loads(path.read_bytes())
            if row.get("skipped"):
                continue
            key = (row["item_id"], row["condition"])
            if key in rows and rows[key]["reply_private"] != row["reply_private"]:
                raise ValueError("conflicting saved replies for an item and condition")
            rows[key] = row
    return rows


def run(items, qwen, mistral, selected):
    eligible = [it for it in items if it["operation"] in {"revoke", "revise"}
                and not type_failure(it) and not acceptance_failure(it)]
    if len(eligible) != 129 or len({it["item_id"] for it in eligible}) != 129:
        raise ValueError("historical 129-item subset changed")

    def program(it, rows, condition):
        row = rows.get((it["item_id"], condition))
        if row is None:
            raise ValueError(f"missing required {condition} reply")
        return score_reply(row["reply_private"], setting_spec_from_dict(it["setting"])).gated_correct

    output = {"subset": "historical a-or-b filter; not the new construction gate", "paired": {}, "selected": {}}
    for model, rows in (("qwen", qwen), ("mistral", mistral)):
        output["paired"][model] = {}
        for op in ("revoke", "revise"):
            groups = defaultdict(list)
            counts = Counter()
            for it in eligible:
                if it["operation"] != op:
                    continue
                left = program(it, rows, "v4-given")
                right = program(it, rows, "CICM-extended-given")
                counts["v4"] += left
                counts["cicm"] += right
                groups[it["base_id"]].append(int(left) - int(right))
            output["paired"][model][op] = {**dict(counts), **bootstrap_mean_ci(groups.values(), draws=10000,
                                                                               seed=20261212)}
    for op in ("revoke", "revise"):
        group = [it for it in eligible if it["operation"] == op]
        output["selected"][op] = {"n": len(group),
                                  "none": sum(program(it, qwen, "none") for it in group),
                                  "v4": sum(program(it, selected, "v4-selected") for it in group),
                                  "cicm": sum(program(it, selected, "CICM-selected") for it in group)}
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="reclaim_20261212_0930 directory")
    args = parser.parse_args()
    root = args.root
    items = json.loads((root / "behavior_v4/items_private.json").read_bytes())["items"]
    qwen = load_rows([root.parent / f"dev3_complete_e9e0755_run/given_gpu{g}/run/rows_private" for g in (0, 1)])
    mistral = load_rows([root / f"mistral_p4_dac2f8c/gpu{g}/rows_private" for g in (0, 1)])
    selected = load_rows([root / f"pair_selected_sdpa_6aeb6857e4dd15332364450564f4878d1609a96a/gpu{g}"
                          for g in (0, 1)])
    print(json.dumps(run(items, qwen, mistral, selected), indent=2))


if __name__ == "__main__":
    main()
