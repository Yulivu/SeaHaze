#!/usr/bin/env python3
"""P8 update-following curves from saved P4 scored rows."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from seahaze.reset.design import is_valid_type_operation

CONDITIONS = ("none", "v4-auto", "v4-given")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rate(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "followed": sum(bool(row["valid"] and row["gated_correct"]) for row in rows),
        "rate": (
            sum(bool(row["valid"] and row["gated_correct"]) for row in rows) / len(rows)
            if rows
            else None
        ),
    }


def _distance_tokens(tokenizer, item: dict) -> int | None:
    if item["operation"] not in {"revoke", "revise"}:
        return None
    update = item.get("positions", {}).get("update_message_index")
    probe = item.get("positions", {}).get("probe_message_index")
    if update is None or probe is None:
        return None
    text = "\n".join(
        str(item["messages"][index].get("content", ""))
        for index in range(int(update) + 1, int(probe) + 1)
    )
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _distance_bins(values: list[int], count: int = 5) -> list[tuple[int, int]]:
    ordered = sorted(set(values))
    if not ordered:
        return []
    edges = [0]
    for index in range(1, count):
        position = min(len(ordered) - 1, round(index * len(ordered) / count))
        edge = ordered[position]
        if edge > edges[-1]:
            edges.append(edge)
    return [
        (
            edges[index],
            edges[index + 1] - 1 if index + 1 < len(edges) else ordered[-1],
        )
        for index in range(len(edges))
    ]


def _merge_small(points: list[dict], minimum: int = 20) -> list[dict]:
    if not points:
        return []
    values = [dict(point) for point in points]
    while len(values) > 1 and any(int(point["n"]) < minimum for point in values):
        index = min(
            range(len(values)),
            key=lambda position: (int(values[position]["n"]), position),
        )
        neighbor = index - 1 if index == len(values) - 1 or (
            index > 0 and int(values[index - 1]["n"]) <= int(values[index + 1]["n"])
        ) else index + 1
        left, right = sorted((index, neighbor))
        merged_n = int(values[left]["n"]) + int(values[right]["n"])
        merged_followed = int(values[left]["followed"]) + int(values[right]["followed"])
        merged = {
            "bin": f"{values[left]['bin']}+{values[right]['bin']}",
            "n": merged_n,
            "followed": merged_followed,
            "rate": merged_followed / merged_n if merged_n else None,
        }
        values[left : right + 1] = [merged]
    return values


def _dimension_curves(rows: list[dict], dimension: str, minimum: int = 20) -> dict:
    output = {}
    for condition in CONDITIONS:
        grouped = defaultdict(list)
        for row in rows:
            if row["condition"] == condition:
                grouped[str(row.get(dimension, "unknown"))].append(row)
        points = [{"bin": key, **_rate(value)} for key, value in sorted(grouped.items())]
        large = [point for point in points if int(point["n"]) >= minimum]
        small = [point for point in points if int(point["n"]) < minimum]
        merged_small = None
        if small:
            small_rows = [
                row
                for key in {point["bin"] for point in small}
                for row in grouped[key]
            ]
            merged_small = {"bin": "merged_small_cells", **_rate(small_rows)}
        output[condition] = {
            "points": large,
            "merged_small": merged_small,
        }
    return output


def _markdown(report: dict) -> str:
    lines = [
        "# P8 update-following curves",
        "",
        "- Update-following is valid-and-correct on revoke/revise items.",
        "- Distance counts tokenized message text after the update through the probe.",
        "- Design-invalid type-operation cells are excluded.",
        "",
    ]
    for dimension, curves in report["curves"].items():
        lines += [
            f"## {dimension}",
            "",
            "| Condition | Bin | n | Followed | Rate |",
            "|---|---|---:|---:|---:|",
        ]
        for condition, values in curves.items():
            for point in values["points"]:
                lines.append(
                    f"| {condition} | {point['bin']} | {point['n']} | "
                    f"{point['followed']} | {point['rate']:.4f} |"
                )
            if values["merged_small"]:
                point = values["merged_small"]
                lines.append(
                    f"| {condition} | merged small cells | {point['n']} | "
                    f"{point['followed']} | {point['rate']:.4f} |"
                )
        lines.append("")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    items = {str(item["item_id"]): item for item in _read_jsonl(args.items)}
    rows = []
    for path in args.scored_rows:
        rows.extend(_read_jsonl(path))
    selected = []
    for row in rows:
        item = items.get(str(row["item_id"]))
        if item is None:
            continue
        if row["condition"] not in CONDITIONS:
            continue
        if row["operation"] not in {"revoke", "revise"}:
            continue
        if not is_valid_type_operation(str(row["reset_type"]), str(row["operation"])):
            continue
        selected.append({**row, "item": item})
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    distances = {}
    for item_id, item in items.items():
        distance = _distance_tokens(tokenizer, item)
        if distance is not None:
            distances[item_id] = distance
    bins = _distance_bins(list(distances.values()))
    distance_rows = []
    for row in selected:
        distance = distances.get(str(row["item_id"]))
        label = next(
            (f"{start}-{end}" for start, end in bins if start <= distance <= end),
            "unknown",
        )
        distance_rows.append({**row, "distance_bin": label})
    distance_curves = {}
    for condition in CONDITIONS:
        grouped = defaultdict(list)
        for row in distance_rows:
            if row["condition"] == condition:
                grouped[row["distance_bin"]].append(row)
        points = [
            {"bin": key, **_rate(value)}
            for key, value in sorted(
                grouped.items(),
                key=lambda pair: int(pair[0].split("-")[0]) if "-" in pair[0] else 10**18,
            )
        ]
        distance_curves[condition] = {
            "points": _merge_small(points, args.minimum),
            "merged_small": None,
        }
    report = {
        "items": len(items),
        "scored_rows": len(rows),
        "eligible_changed_rows": len(selected),
        "distance_bins": [list(value) for value in bins],
        "curves": {
            "update_to_probe_tokens": distance_curves,
            "history_tokens": _dimension_curves(selected, "history_tokens", args.minimum),
            "r_count": _dimension_curves(selected, "r_count", args.minimum),
            "ambiguity": _dimension_curves(selected, "ambiguity", args.minimum),
            "reset_type": _dimension_curves(selected, "reset_type", args.minimum),
        },
    }
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    (args.out / "p8_curves.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out / "P8_CURVES.md").write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"eligible_changed_rows": len(selected), "distance_bins": report["distance_bins"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--scored-rows", type=Path, nargs="+", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minimum", type=int, default=20)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
