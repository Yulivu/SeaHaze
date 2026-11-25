#!/usr/bin/env python3
"""P0b Supplement 10 stage U analysis.

Reads the per-base JSONL emitted by scripts/s10_run.py, computes 2-fold out-of-fold parameter
selection per (method family, location), grouped-bootstrap intervals, controls, detection
precision/recall, and the U1/U2/U3 decisions. CPU only; no experiment scoring code is imported.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SEED = 20261122
DRAWS = 1000
ARRANGEMENTS = ("hold", "modify", "withdraw")
GRIDS = {
    "amp": [0.5, 1.0, 2.0, 4.0, 8.0],
    "sub": [0.5, 1.0, 1.5, 2.0],
    "both": [(1.0, 0.5), (1.0, 1.0), (2.0, 0.5), (2.0, 1.0), (4.0, 0.5), (4.0, 1.0)],
    "ada": [1.0, 4.0, 16.0],
}
CONTROLS = ["ctx|hint", "ctx|mark_ideal", "ctx|mark_det", "ctx|recall", "ctx|fixed_ideal", "ctx|fixed_append"]
KNOWLEDGE_HISTORIES = {"oracle", "s_with_short_distractors"}


def config_name(family: str, loc: str, param: Any) -> str:
    if family == "both":
        beta, gamma = (float(value) for value in param)
        return f"both|{loc}|{beta}|{gamma}"
    return f"{family}|{loc}|{float(param)}"


def load_points(path: Path, variant_mode: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    points: list[dict[str, Any]] = []
    infos: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        info = row["info"]
        infos[info["base_id"]] = info
        for point in row["points"]:
            variant = str(point.get("variant", "original"))
            if variant_mode == "paraphrase" and not variant.startswith("paraphrase"):
                continue
            if variant_mode == "original" and variant != "original":
                continue
            item = dict(point)
            item["base_id"] = info["base_id"]
            item["arrangement"] = item.get("arrangement") or "stale"
            item["ideal_upd"] = info.get("ideal_upd", [])
            item["det_upd"] = info.get("det_upd", [])
            item["det_old"] = info.get("det_old", [])
            points.append(item)
    return points, infos


def effective_ids(summary_path: Path | None) -> set[str] | None:
    if summary_path is None or not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ids = summary.get("sources", {}).get("ritual_rules", {}).get("effective_ids")
    return set(ids) if ids else None


def margin(point: dict[str, Any], config: str) -> float | None:
    value = point["scores"].get(config)
    if value is None:
        return None
    return float(value[0]) - float(value[1])


def errors_for(points: list[dict[str, Any]], config: str, arrangements: tuple[str, ...]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for point in points:
        if point["arrangement"] not in arrangements:
            continue
        value = margin(point, config)
        if value is None:
            continue
        out[point["base_id"]].append(int(value <= 0))
    return dict(out)


def pooled_rate(groups: dict[str, list[int]]) -> float:
    values = [value for group in groups.values() for value in group]
    return float(np.mean(values)) if values else float("nan")


def boot_rate(groups: dict[str, list[int]]) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    ids = sorted(groups)
    draws = np.full(DRAWS, np.nan)
    if ids:
        masks = rng.integers(0, len(ids), size=(DRAWS, len(ids)))
        for draw, sample in enumerate(masks):
            values = [value for index in sample for value in groups[ids[int(index)]]]
            draws[draw] = float(np.mean(values)) if values else np.nan
    values = [value for group in groups.values() for value in group]
    return {
        "n_groups": len(groups),
        "n_points": len(values),
        "mean": float(np.mean(values)) if values else float("nan"),
        "low": float(np.nanquantile(draws, 0.025)) if np.any(np.isfinite(draws)) else float("nan"),
        "high": float(np.nanquantile(draws, 0.975)) if np.any(np.isfinite(draws)) else float("nan"),
    }


def boot_paired(left: dict[str, list[int]], right: dict[str, list[int]]) -> dict[str, Any]:
    ids = sorted(set(left) & set(right))
    rng = np.random.default_rng(SEED)
    diffs = np.full(DRAWS, np.nan)
    if ids:
        masks = rng.integers(0, len(ids), size=(DRAWS, len(ids)))
        for draw, sample in enumerate(masks):
            lv = [value for index in sample for value in left[ids[int(index)]]]
            rv = [value for index in sample for value in right[ids[int(index)]]]
            diffs[draw] = float(np.mean(lv) - np.mean(rv)) if lv and rv else np.nan
    lv = [value for i in ids for value in left[i]]
    rv = [value for i in ids for value in right[i]]
    return {
        "n_groups": len(ids),
        "n_left": len(lv),
        "n_right": len(rv),
        "mean": float(np.mean(lv) - np.mean(rv)) if lv and rv else float("nan"),
        "low": float(np.nanquantile(diffs, 0.025)) if np.any(np.isfinite(diffs)) else float("nan"),
        "high": float(np.nanquantile(diffs, 0.975)) if np.any(np.isfinite(diffs)) else float("nan"),
    }


def combine_groups(groups_list: list[dict[str, list[int]]]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for groups in groups_list:
        for base, values in groups.items():
            out[base].extend(values)
    return dict(out)


def folds(base_ids: list[str]) -> dict[str, str]:
    ids = sorted(base_ids)
    rng = np.random.default_rng(SEED)
    rng.shuffle(ids)
    return {base: ("a" if index % 2 == 0 else "b") for index, base in enumerate(ids)}


def boot_fold_mean(
    groups: dict[str, list[int]], assignment: dict[str, str],
    right: dict[str, list[int]] | None = None,
) -> dict[str, Any]:
    """Average held-out fold rates equally, resampling base IDs within each fold.

    If right is provided, use the same resampled bases for a paired difference.
    The interval is conditional on the already-selected fold parameters.
    The pooled count and rate are reported separately; unequal fold sizes mean
    the pooled rate is not necessarily the equal-fold mean.
    """
    if right is not None and (
        set(groups) != set(right) or any(len(groups[base]) != len(right[base]) for base in groups)
    ):
        raise ValueError("paired groups or point counts differ")
    ids = sorted(groups)
    if any(base not in assignment or assignment[base] not in ("a", "b") for base in ids):
        raise ValueError("missing fold assignment")
    fold_ids = {fold: [base for base in ids if assignment[base] == fold] for fold in ("a", "b")}
    if any(not members for members in fold_ids.values()):
        raise ValueError("each fold must contain at least one base for this metric")

    def rate(members: list[str], source: dict[str, list[int]]) -> float:
        values = [value for base in members for value in source[base]]
        if not values:
            raise ValueError("fold contains no evaluation points")
        return float(np.mean(values))

    def statistic(members: list[str]) -> float:
        value = rate(members, groups)
        return value if right is None else value - rate(members, right)

    fold_rates = {fold: statistic(members) for fold, members in fold_ids.items()}
    rng = np.random.default_rng(SEED)
    draws = np.empty((2, DRAWS))
    for fold_index, fold in enumerate(("a", "b")):
        members = fold_ids[fold]
        masks = rng.integers(0, len(members), size=(DRAWS, len(members)))
        for draw, sample in enumerate(masks):
            draws[fold_index, draw] = statistic([members[int(index)] for index in sample])
    distribution = draws.mean(axis=0)
    left_points = sum(len(groups[base]) for base in ids)
    result = {
        "n_groups": len(ids),
        "mean": float(np.mean(list(fold_rates.values()))),
        "low": float(np.quantile(distribution, 0.025)),
        "high": float(np.quantile(distribution, 0.975)),
        "fold_means": fold_rates,
        "fold_groups": {fold: len(members) for fold, members in fold_ids.items()},
        "pooled_mean": statistic(ids),
        "aggregation": "equal_fold_mean",
    }
    if right is None:
        result["n_points"] = left_points
    else:
        result["n_left"] = left_points
        result["n_right"] = sum(len(right[base]) for base in ids)
    return result


def train_test(
    points: list[dict[str, Any]], assignment: dict[str, str], held_out: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [p for p in points if assignment[p["base_id"]] != held_out]
    test = [p for p in points if assignment[p["base_id"]] == held_out]
    return train, test


def select_param(train: list[dict[str, Any]], family: str, loc: str, baseline_hold: float) -> dict[str, Any]:
    best = None
    for param in GRIDS[family]:
        config = config_name(family, loc, param)
        e_mod = pooled_rate(errors_for(train, config, ("modify",)))
        e_wd = pooled_rate(errors_for(train, config, ("withdraw",)))
        e_hold = pooled_rate(errors_for(train, config, ("hold",)))
        constraint = e_hold <= baseline_hold + 0.05
        penalty = 2.0 * max(0.0, e_hold - (baseline_hold + 0.05))
        candidate = {
            "param": param,
            "objective": (e_mod + e_wd) / 2.0 + penalty,
            "constraint": bool(constraint),
            "modify": e_mod,
            "withdraw": e_wd,
            "hold": e_hold,
        }
        key = (0 if constraint else 1, candidate["objective"], str(param))
        if best is None or key < (0 if best["constraint"] else 1, best["objective"], str(best["param"])):
            best = candidate
    assert best is not None
    return best


def oof_evaluate(points: list[dict[str, Any]], family: str, loc: str) -> dict[str, Any]:
    assignment = folds(sorted({p["base_id"] for p in points}))
    per_fold: dict[str, Any] = {}
    groups_by_arr: dict[str, dict[str, list[int]]] = {arr: {} for arr in ARRANGEMENTS}
    for held in ("a", "b"):
        train, test = train_test(points, assignment, held)
        baseline_hold = pooled_rate(errors_for(train, "full", ("hold",)))
        selected = select_param(train, family, loc, baseline_hold)
        config = config_name(family, loc, selected["param"])
        per_fold[held] = {
            "train_bases": len({p["base_id"] for p in train}),
            "test_bases": len({p["base_id"] for p in test}),
            "baseline_hold": baseline_hold,
            "selected": selected,
        }
        for arr in ARRANGEMENTS:
            for base, values in errors_for(test, config, (arr,)).items():
                groups_by_arr[arr].setdefault(base, []).extend(values)
    combined = combine_groups([groups_by_arr["modify"], groups_by_arr["withdraw"]])
    return {
        "folds": per_fold,
        "oof": {arr: boot_fold_mean(groups_by_arr[arr], assignment) for arr in ARRANGEMENTS},
        "combined_modify_withdraw": boot_fold_mean(combined, assignment),
        "groups": groups_by_arr,
    }


def oof_fixed(points: list[dict[str, Any]], config: str) -> dict[str, Any]:
    assignment = folds(sorted({p["base_id"] for p in points}))
    groups_by_arr: dict[str, dict[str, list[int]]] = {arr: {} for arr in ARRANGEMENTS}
    for held in ("a", "b"):
        _train, test = train_test(points, assignment, held)
        for arr in ARRANGEMENTS:
            for base, values in errors_for(test, config, (arr,)).items():
                groups_by_arr[arr].setdefault(base, []).extend(values)
    combined = combine_groups([groups_by_arr["modify"], groups_by_arr["withdraw"]])
    return {
        "oof": {arr: boot_fold_mean(groups_by_arr[arr], assignment) for arr in ARRANGEMENTS},
        "combined_modify_withdraw": boot_fold_mean(combined, assignment),
        "groups": groups_by_arr,
    }


def fallback_comparison_groups(points: list[dict[str, Any]]) -> dict[str, list[int]]:
    return errors_for(points, "amp|det|1.0", ("modify", "withdraw"))


def knowledge_u2(points: list[dict[str, Any]], config: str, *, fallback: bool, arm: str) -> dict[str, Any]:
    """Evaluate both U2 histories on complete matched points, never a partial subset."""
    if {p.get("history") for p in points} != KNOWLEDGE_HISTORIES:
        raise ValueError("U2 requires exactly both knowledge histories")
    per_history = {}
    for history in sorted(KNOWLEDGE_HISTORIES):
        subset = [p for p in points if p["history"] == history]
        ids = [p["base_id"] for p in subset]
        if not ids or len(ids) != len(set(ids)) or any(p["arrangement"] != "stale" for p in subset):
            raise ValueError("U2 requires one stale point per base and history")
        for point in subset:
            for name in ("full", config):
                values = point["scores"].get(name)
                if (not isinstance(values, list) or len(values) != 2
                        or not all(np.isfinite(float(value)) for value in values)):
                    raise ValueError("U2 missing or non-finite matched candidate scores")
        full_groups = errors_for(subset, "full", ("stale",))
        method_groups = errors_for(subset, config, ("stale",))
        if set(full_groups) != set(ids) or set(method_groups) != set(ids):
            raise ValueError("U2 unmatched base IDs")
        assignment = folds(ids)
        full_rate = boot_fold_mean(full_groups, assignment)
        method_rate = boot_fold_mean(method_groups, assignment)
        full_rate["errors"] = sum(sum(group) for group in full_groups.values())
        method_rate["errors"] = sum(sum(group) for group in method_groups.values())
        diff = boot_fold_mean(method_groups, assignment, full_groups)
        per_history[history] = {
            "config": config,
            "full": full_rate,
            "method": method_rate,
            "paired_method_minus_full": diff,
            "half_full": method_rate["mean"] < 0.5 * full_rate["mean"],
            "interval_upper_below_zero": diff["high"] < 0,
        }
    return {"status": "RUN_FALLBACK_U1_FAIL" if fallback else "RUN", "fallback": fallback,
            "selected_arm": arm, "config": config, "history": per_history,
            "pass": all(v["half_full"] and v["interval_upper_below_zero"] for v in per_history.values())}


def in_sample_best(points: list[dict[str, Any]], family: str, loc: str, baseline_hold: float) -> dict[str, Any]:
    selected = select_param(points, family, loc, baseline_hold)
    config = config_name(family, loc, selected["param"])
    return {
        "config": config,
        "selected": selected,
        "rates": {arr: boot_rate(errors_for(points, config, (arr,))) for arr in ARRANGEMENTS},
    }


def detection_metrics(infos: dict[str, dict[str, Any]]) -> dict[str, Any]:
    def key(ref: Any) -> tuple[int, int]:
        return int(ref[0]), int(ref[1])

    step1_tp = step1_pred = step1_truth = 0
    step2_tp = step2_pred = step2_truth = 0
    for info in infos.values():
        ideal = {key(ref) for ref in info.get("ideal_upd", [])}
        det = {key(ref) for ref in info.get("det_upd", [])}
        step1_tp += len(ideal & det)
        step1_pred += len(det)
        step1_truth += len(ideal)
        # Count all bases: conditioning on a correctly detected update hides both
        # missed old messages and false positives on other detections.
        ideal_old = {key(ref) for ref in info.get("ideal_old", [])}
        det_old = {key(ref) for ref in info.get("det_old", [])}
        step2_tp += len(ideal_old & det_old)
        step2_pred += len(det_old)
        step2_truth += len(ideal_old)
    return {
        "step1": {
            "tp": step1_tp,
            "predicted": step1_pred,
            "truth": step1_truth,
            "precision": step1_tp / step1_pred if step1_pred else float("nan"),
            "recall": step1_tp / step1_truth if step1_truth else float("nan"),
        },
        "step2": {
            "tp": step2_tp,
            "predicted": step2_pred,
            "truth": step2_truth,
            "precision": step2_tp / step2_pred if step2_pred else float("nan"),
            "recall": step2_tp / step2_truth if step2_truth else float("nan"),
            "scope": "per-base union; cached detector does not retain update-to-old links",
        },
    }


def _fmt(rate: dict[str, Any]) -> str:
    if not rate or rate.get("n_points", 0) == 0:
        return "NOT_RUN"
    return f"{rate['mean']:.3f} [{rate['low']:.3f},{rate['high']:.3f}] ({rate['n_points']})"


def markdown(results: dict[str, Any]) -> str:
    lines = ["# Stage U summary", ""]
    data = results["data"]
    lines.append(f"Rules bases: {data['bases']}, points: {data['points']}, variants: {data['variant_mode']}.")
    lines.append("")
    lines.append(
        "| method/location | selected params (fold a / fold b) | OOF modify | OOF withdraw | OOF hold | "
        "OOF modify+withdraw |"
    )
    lines.append("|---|---|---|---|---|---|")
    full = results["full"]
    lines.append(
        f"| full | - | {_fmt(full['oof']['modify'])} | {_fmt(full['oof']['withdraw'])} | "
        f"{_fmt(full['oof']['hold'])} | {_fmt(full['combined_modify_withdraw'])} |"
    )
    for arm, value in results["methods"].items():
        params = [value["folds"][f]["selected"]["param"] for f in ("a", "b")]
        lines.append(
            f"| {arm} | {params[0]} / {params[1]} | {_fmt(value['oof']['modify'])} | "
            f"{_fmt(value['oof']['withdraw'])} | "
            f"{_fmt(value['oof']['hold'])} | {_fmt(value['combined_modify_withdraw'])} |"
        )
    lines.append("")
    for name, value in results["controls"].items():
        lines.append(
            f"| {name} | - | {_fmt(value['oof']['modify'])} | {_fmt(value['oof']['withdraw'])} | "
            f"{_fmt(value['oof']['hold'])} | {_fmt(value['combined_modify_withdraw'])} |"
        )
    lines.append("")
    det = results["detection"]
    lines.append(
        "Detection (micro): step1 P/R = {:.3f}/{:.3f}; step2 P/R = {:.3f}/{:.3f}.".format(
            det["step1"]["precision"], det["step1"]["recall"], det["step2"]["precision"], det["step2"]["recall"]
        )
    )
    u1 = results["U1"]
    lines.append("")
    selected = None if not u1["selected"] else u1["selected"]["arm"]
    lines.append(f"U1: {'PASS' if u1['pass'] else 'FAIL'}; selected={selected}")
    lines.append(f"U2: {results['U2'].get('status', results['U2'].get('pass'))}")
    lines.append(f"U3: {results['U3'].get('status', results['U3'].get('pass'))}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", required=True)
    ap.add_argument("--stage-a-summary", default=None)
    ap.add_argument("--variant-mode", choices=("paraphrase", "original"), default="paraphrase")
    ap.add_argument("--out", required=True, help="JSON output path; .md is written next to it")
    ap.add_argument("--ku", default=None, help="comma-separated KU JSONL files (oracle,distractor)")
    args = ap.parse_args()

    points, infos = load_points(Path(args.rules), args.variant_mode)
    effective = effective_ids(Path(args.stage_a_summary)) if args.stage_a_summary else None
    if effective:
        points = [p for p in points if p["base_id"] in effective]
        infos = {base: info for base, info in infos.items() if base in effective}
    print(f"points={len(points)} bases={len(infos)} variants={args.variant_mode}", flush=True)

    assignment = folds(sorted({p["base_id"] for p in points}))
    baseline_full = oof_fixed(points, "full")
    baseline_hold = baseline_full["oof"]["hold"]["mean"]
    baseline_hold_in_sample = pooled_rate(errors_for(points, "full", ("hold",)))
    results: dict[str, Any] = {
        "data": {
            "rules": args.rules,
            "variant_mode": args.variant_mode,
            "bases": len(infos),
            "points": len(points),
            "effective_filter": bool(effective),
        },
        "full": {
            "oof": baseline_full["oof"],
            "combined_modify_withdraw": baseline_full["combined_modify_withdraw"],
            "groups": baseline_full["groups"],
        },
        "methods": {},
        "controls": {},
    }
    for family in GRIDS:
        locations = ("ideal", "det", "recent") if family in ("amp", "ada") else ("ideal", "det")
        for loc in locations:
            arm = f"{family}|{loc}"
            oof = oof_evaluate(points, family, loc)
            results["methods"][arm] = {
                "family": family,
                "loc": loc,
                "oof": oof["oof"],
                "combined_modify_withdraw": oof["combined_modify_withdraw"],
                "folds": oof["folds"],
                "groups": oof["groups"],
                "in_sample": in_sample_best(points, family, loc, baseline_hold_in_sample),
            }
    for control in CONTROLS + [f"cad|none|{beta}" for beta in GRIDS["amp"]]:
        if not any(control in p["scores"] for p in points):
            continue
        results["controls"][control] = oof_fixed(points, control)
    results["detection"] = detection_metrics(infos)

    u1 = {"pass": False, "arms": [], "selected": None, "ideal": []}
    for arm, data in results["methods"].items():
        modify = data["oof"]["modify"]
        withdraw = data["oof"]["withdraw"]
        hold = data["oof"]["hold"]
        passed = modify["mean"] <= 0.20 and withdraw["mean"] <= 0.20 and hold["mean"] <= baseline_hold + 0.05
        record = {
            "arm": arm,
            "modify": modify,
            "withdraw": withdraw,
            "hold": hold,
            "passed": bool(passed),
            "combined": data["combined_modify_withdraw"],
        }
        if arm.endswith("|ideal"):
            u1["ideal"].append(record)
        elif arm.endswith("|det") or arm.endswith("|recent"):
            u1["arms"].append(record)
            if passed and (u1["selected"] is None or record["combined"]["mean"] < u1["selected"]["combined"]["mean"]):
                u1["selected"] = record
    u1["pass"] = u1["selected"] is not None
    results["U1"] = u1
    results["U2"] = {"pass": False, "status": "NOT_RUN"}
    results["U3"] = {"pass": False, "status": "NOT_RUN"}

    if args.ku:
        ku_points: list[dict[str, Any]] = []
        for value in args.ku.split(","):
            pts, _ = load_points(Path(value), "original")
            ku_points.extend(pts)
        fallback = u1["selected"] is None
        arm = "amp|det" if fallback else u1["selected"]["arm"]
        family, loc = arm.split("|")
        param = 1.0 if fallback else results["methods"][arm]["in_sample"]["selected"]["param"]
        param = tuple(param) if family == "both" else float(param)
        config = config_name(family, loc, param)
        results["U2"] = knowledge_u2(ku_points, config, fallback=fallback, arm=arm)

    if u1["selected"]:
        arm = u1["selected"]["arm"]
        method_groups = results["methods"][arm]["groups"]
        method_combined = combine_groups([method_groups["modify"], method_groups["withdraw"]])
        controls = [(name, data["combined_modify_withdraw"]) for name, data in results["controls"].items()]
        controls.sort(key=lambda item: item[1]["mean"])
        if controls:
            control_name = controls[0][0]
            control_groups = combine_groups(
                [
                    results["controls"][control_name]["groups"]["modify"],
                    results["controls"][control_name]["groups"]["withdraw"],
                ]
            )
            diff = boot_fold_mean(method_combined, assignment, control_groups)
            results["U3"] = {
                "status": "RUN",
                "method": arm,
                "control": control_name,
                "method_rate": boot_fold_mean(method_combined, assignment),
                "control_rate": boot_fold_mean(control_groups, assignment),
                "paired_method_minus_control": diff,
                "pass": bool(diff["high"] < 0),
            }
    elif results["controls"]:
        fallback_combined = fallback_comparison_groups(points)
        controls = [(name, data["combined_modify_withdraw"]) for name, data in results["controls"].items()]
        controls.sort(key=lambda item: item[1]["mean"])
        control_name = controls[0][0]
        control_groups = combine_groups(
            [
                results["controls"][control_name]["groups"]["modify"],
                results["controls"][control_name]["groups"]["withdraw"],
            ]
        )
        diff = boot_fold_mean(fallback_combined, assignment, control_groups)
        results["U3"] = {
            "status": "NOT_APPLICABLE_U1_FAIL",
            "method": "amp|det|1.0",
            "control": control_name,
            "method_rate": boot_fold_mean(fallback_combined, assignment),
            "control_rate": boot_fold_mean(control_groups, assignment),
            "paired_method_minus_control": diff,
            "fallback_comparison_pass": bool(diff["high"] < 0),
            "pass": False,
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".md").write_text(markdown(results), encoding="utf-8")
    summary = {
        "U1": results["U1"]["pass"],
        "selected": (results["U1"]["selected"] or {}).get("arm"),
        "U3": results["U3"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
