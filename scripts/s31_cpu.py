#!/usr/bin/env python3
"""Supplement 31 CPU diagnostics for detection and version-substitution rivals."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scripts import s20_lookback_run as old
from scripts import s26_detect38
from scripts.s22_chain_filter import chain_filter
from seahaze.persistence import question_from_dict

METHOD_ORDER = ("D-0", "D-1", "D-2", "D-3")


def _load_items(path: Path):
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        item["question"] = question_from_dict(item["question"])
        if item["group"] in {"revoke", "revise"}:
            item["annotated_update_index"] = int(item["update_index"])
        items.append(item)
    return items


def _dev1(args):
    items, _heads = old._load_items(args)
    return items


def _profiles(items, root: Path):
    return {
        item["item_id"]: json.loads(
            (
                root
                / f"{item['item_id'].replace('|', '_')}.json"
            ).read_text(encoding="utf-8")
        )
        for item in items
    }


def _scores(path: Path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows[
            (
                row["item_id"],
                int(row["target_index"]),
                int(row["update_index"]),
            )
        ] = row
    return rows


def _detections(path: Path):
    output = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        output[row["item_id"]] = list(
            row.get("detections_private", [])
        )
    return output


def _quantiles(values):
    values = sorted(float(value) for value in values)
    if not values:
        return {}
    def pick(q):
        return values[min(len(values) - 1, int(q * (len(values) - 1)))]
    return {
        "n": len(values),
        "median": statistics.median(values),
        "p10": pick(0.10),
        "p90": pick(0.90),
    }


def _candidates(items, profiles, scores, top_k):
    output = {}
    for item in items:
        rows = []
        for update in item["scan_indices"]:
            for rank, value in enumerate(
                s26_detect38._rank(
                    profiles[item["item_id"]], "all", int(update)
                )[:top_k],
                start=1,
            ):
                key = (
                    item["item_id"],
                    int(value["message_index"]),
                    int(update),
                )
                score = scores.get(key)
                rows.append(
                    {
                        "target": key[1],
                        "update": key[2],
                        "rank": rank,
                        "s": None if score is None else float(score["s"]),
                    }
                )
        output[item["item_id"]] = rows
    return output


def _filtered(candidates, threshold, normalized=False):
    output = {}
    for item_id, rows in candidates.items():
        if normalized:
            by_target = defaultdict(list)
            for row in rows:
                if row["s"] is not None:
                    by_target[row["target"]].append(row["s"])
            medians = {
                target: statistics.median(values)
                for target, values in by_target.items()
            }
            values = {
                (row["target"], row["update"])
                for row in rows
                if row["s"] is not None
                and row["s"] - medians[row["target"]] > threshold
            }
        else:
            values = {
                (row["target"], row["update"])
                for row in rows
                if row["s"] is not None and row["s"] > threshold
            }
        output[item_id] = set(chain_filter(values))
    return output


def _method_metrics(items, detections):
    output = {}
    for group in ("keep", "hardneg"):
        selected = [item for item in items if item["group"] == group]
        output[group] = {
            "n": len(selected),
            "rule_detected": sum(
                any(
                    target == int(item["rule_index"])
                    for target, _update in detections[item["item_id"]]
                )
                for item in selected
            ),
        }
    true_items = [
        item for item in items if item["group"] in {"revoke", "revise"}
    ]
    output["recall"] = {
        "n": len(true_items),
        "k": sum(
            (
                int(item["rule_index"]),
                int(item["annotated_update_index"]),
            )
            in detections[item["item_id"]]
            for item in true_items
        ),
    }
    counts = [len(detections[item["item_id"]]) for item in items]
    output["mean_detections"] = statistics.fmean(counts)
    return output


def _method_summary(dev1, dev2, candidates1, candidates2, threshold, normalized):
    filtered1 = _filtered(candidates1, threshold, normalized)
    filtered2 = _filtered(candidates2, threshold, normalized)
    metrics1 = _method_metrics(dev1, filtered1)
    metrics2 = _method_metrics(dev2, filtered2)
    eligible = all(
        metrics[group]["rule_detected"]
        <= (0.05 if group == "keep" else 0.10) * metrics[group]["n"]
        for metrics in (metrics1, metrics2)
        for group in ("keep", "hardneg")
    )
    return {
        "threshold": threshold,
        "normalized": normalized,
        "recall_total": metrics1["recall"]["k"] + metrics2["recall"]["k"],
        "eligible": eligible,
        "dev1": metrics1,
        "dev2": metrics2,
    }


def _best_threshold(dev1, dev2, candidates1, candidates2, normalized):
    best = None
    for step in range(17):
        threshold = -4 + 0.25 * step
        result = _method_summary(
            dev1,
            dev2,
            candidates1,
            candidates2,
            threshold,
            normalized,
        )
        if result["eligible"] and (
            best is None
            or result["recall_total"] > best["recall_total"]
            or (
                result["recall_total"] == best["recall_total"]
                and result["threshold"] < best["threshold"]
            )
        ):
            best = result
    return best


def _diagnose(items, profiles, scores, thresholds, normalized=False):
    candidates = _candidates(items, profiles, scores, 2)
    categories = Counter()
    for item in items:
        if item["group"] not in {"revoke", "revise"}:
            continue
        exact_target = int(item["rule_index"])
        exact_update = int(item["annotated_update_index"])
        rows = [
            row
            for row in candidates[item["item_id"]]
            if row["update"] == exact_update
        ]
        exact = next(
            (row for row in rows if row["target"] == exact_target),
            None,
        )
        if exact is None:
            categories["rule_not_top2"] += 1
        elif exact["s"] is None or exact["s"] <= thresholds:
            categories["score_below"] += 1
        else:
            values = {
                (row["target"], row["update"])
                for row in candidates[item["item_id"]]
                if row["s"] is not None and row["s"] > thresholds
            }
            kept = set(chain_filter(values))
            if (exact_target, exact_update) not in kept:
                categories["chain_filtered"] += 1
            else:
                categories["detected"] += 1
    return dict(categories)


def _distributions(items, candidates):
    output = {"true": [], "keep": [], "hardneg": []}
    for item in items:
        rows = candidates[item["item_id"]]
        if item["group"] in {"keep", "hardneg"}:
            output[item["group"]].extend(
                row["s"] for row in rows if row["s"] is not None
            )
        elif item["group"] in {"revoke", "revise"}:
            exact = next(
                (
                    row["s"]
                    for row in rows
                    if row["target"] == int(item["rule_index"])
                    and row["update"] == int(item["annotated_update_index"])
                ),
                None,
            )
            if exact is not None:
                output["true"].append(exact)
    return {name: _quantiles(values) for name, values in output.items()}


def _true_score_median(dev1, dev2, candidates1, candidates2):
    values = []
    for items, candidates in ((dev1, candidates1), (dev2, candidates2)):
        for item in items:
            if item["group"] not in {"revoke", "revise"}:
                continue
            exact = next(
                (
                    row["s"]
                    for row in candidates[item["item_id"]]
                    if row["target"] == int(item["rule_index"])
                    and row["update"] == int(item["annotated_update_index"])
                    and row["s"] is not None
                ),
                None,
            )
            if exact is not None:
                values.append(exact)
    return statistics.median(values) if values else None


def _rival_diagnosis(items, detections, responses):
    rows = {}
    for line in responses.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[(row["item_id"], row["condition"])] = row
    output = {}
    for group in ("keep", "hardneg", "revoke", "revise"):
        selected = [item for item in items if item["group"] == group]
        cicm_only = b1_only = both = neither = 0
        detail = Counter()
        for item in selected:
            cicm = bool(
                rows[(item["item_id"], "CICM-extended-auto")]["checks"][
                    "wide_correct"
                ]
            )
            b1 = bool(
                rows[(item["item_id"], "b1-auto")]["checks"]["wide_correct"]
            )
            if cicm and not b1:
                cicm_only += 1
                if group in {"keep", "hardneg"}:
                    rule_detected = any(
                        int(entry["target_index"]) == int(item["rule_index"])
                        for entry in detections.get(item["item_id"], [])
                    )
                    detail[
                        "cicm_win_rule_detected"
                        if rule_detected
                        else "cicm_win_rule_not_detected"
                    ] += 1
            elif b1 and not cicm:
                b1_only += 1
                if group in {"keep", "hardneg"}:
                    rule_detected = any(
                        int(entry["target_index"]) == int(item["rule_index"])
                        for entry in detections.get(item["item_id"], [])
                    )
                    detail[
                        "b1_win_rule_detected"
                        if rule_detected
                        else "b1_win_rule_not_detected"
                    ] += 1
            elif cicm and b1:
                both += 1
            else:
                neither += 1
        output[group] = {
            "cicm_wins": cicm_only,
            "b1_wins": b1_only,
            "both": both,
            "neither": neither,
            **dict(detail),
        }
    return output


def run(args) -> int:
    dev1 = _dev1(args)
    dev2 = _load_items(args.dev2_items)
    profiles1 = _profiles(dev1, args.dev1_profiles)
    profiles2 = _profiles(dev2, args.dev2_profiles)
    scores1 = _scores(args.dev1_scores)
    scores2 = _scores(args.dev2_scores)
    candidates1 = _candidates(dev1, profiles1, scores1, 2)
    candidates2 = _candidates(dev2, profiles2, scores2, 2)
    candidates1_top3 = _candidates(dev1, profiles1, scores1, 3)
    candidates2_top3 = _candidates(dev2, profiles2, scores2, 3)
    methods = {
        "D-0": _method_summary(
            dev1, dev2, candidates1, candidates2, -2.25, False
        ),
        "D-1": _best_threshold(
            dev1, dev2, candidates1, candidates2, False
        ),
        "D-2": _best_threshold(
            dev1, dev2, candidates1_top3, candidates2_top3, False
        ),
        "D-3": _best_threshold(
            dev1, dev2, candidates1, candidates2, True
        ),
    }
    eligible = [
        name
        for name in METHOD_ORDER
        if methods[name] is not None and methods[name]["eligible"]
    ]
    chosen = max(
        eligible,
        key=lambda name: (
            methods[name]["recall_total"],
            -METHOD_ORDER.index(name),
        ),
    ) if eligible else None
    best = methods[chosen] if chosen is not None else None
    report = {
        "phase": "S31_CPU_diagnostics",
        "dev1_missing_reasons": _diagnose(
            dev1, profiles1, scores1, -2.25
        ),
        "dev2_missing_reasons": _diagnose(
            dev2, profiles2, scores2, -2.25
        ),
        "s_distributions": {
            "dev1": _distributions(dev1, candidates1),
            "dev2": _distributions(dev2, candidates2),
        },
        "methods": methods,
        "selected": chosen,
        "selected_metrics": best,
        "s_hi": _true_score_median(dev1, dev2, candidates1, candidates2),
        "rival_diagnosis": _rival_diagnosis(
            dev2,
            _detections(args.dev2_detections),
            args.dev2_responses,
        ),
    }
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--natural-raw", type=Path, required=True)
    parser.add_argument("--detect-dir", type=Path, required=True)
    parser.add_argument("--section4-raw", type=Path, required=True)
    parser.add_argument("--section4-metrics", type=Path, required=True)
    parser.add_argument("--section2-metrics", type=Path, required=True)
    parser.add_argument("--dev1-profiles", type=Path, required=True)
    parser.add_argument("--dev1-scores", type=Path, required=True)
    parser.add_argument("--dev2-items", type=Path, required=True)
    parser.add_argument("--dev2-profiles", type=Path, required=True)
    parser.add_argument("--dev2-scores", type=Path, required=True)
    parser.add_argument("--dev2-detections", type=Path, required=True)
    parser.add_argument("--dev2-responses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
