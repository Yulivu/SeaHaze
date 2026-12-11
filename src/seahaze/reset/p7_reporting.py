"""P7 scoring filters and dialogue-clustered metric intervals."""

from __future__ import annotations

import random
import statistics
from collections import defaultdict

from seahaze.reset.design import filter_p7_rows


def _point(rows: list[dict]) -> dict:
    if not rows:
        return {}

    def mean(values):
        values = list(values)
        return statistics.fmean(values) if values else None

    changed = [r for r in rows if r["operation"] in {"revoke", "revise"}]
    keep = [r for r in rows if r["operation"] == "keep"]
    mention = [r for r in rows if r["operation"] == "mention"]
    out = {
        "n": len(rows),
        "target_score": mean(float(r["gated_correct"]) for r in rows),
        "raw_score": mean(float(r["raw_correct"]) for r in rows),
        "invalid_rate": mean(float(not r["valid"]) for r in rows),
        "lva": mean(float(r["valid"] and r["gated_correct"]) for r in changed),
        "recurrence_rate": mean(float(r["valid"] and r["old_match"]) for r in changed),
        "keep_rate": mean(float(r["valid"] and r["gated_correct"]) for r in keep),
        "false_revoke_rate": mean(float(r["valid"] and not r["old_match"]) for r in mention),
        "cross_use_rate": mean(float(r["valid"] and r["cross_use"]) for r in rows),
    }
    out["composite_score"] = (
        statistics.fmean([out["lva"], out["keep_rate"], 1 - out["false_revoke_rate"], 1 - out["cross_use_rate"]])
        if all(out[k] is not None for k in ("lva", "keep_rate", "false_revoke_rate", "cross_use_rate"))
        else None
    )
    return out


def metric_intervals(
    rows: list[dict], *, draws: int = 1000, seed: int = 20261209, include_invalid: bool = False,
) -> dict:
    selected = filter_p7_rows(rows, include_invalid=include_invalid)
    result = _point(selected)
    if not result:
        return {}
    if draws < 1:
        raise ValueError("bootstrap draws must be positive")
    grouped = defaultdict(list)
    for row in selected:
        grouped[str(row["base_id"])].append(row)
    groups = [grouped[key] for key in sorted(grouped)]
    values = {key: [] for key in result if key != "n"}
    rng = random.Random(seed)
    for _ in range(draws):
        sample = [row for _ in groups for row in groups[rng.randrange(len(groups))]]
        metric = _point(sample)
        for key in values:
            if metric[key] is not None:
                values[key].append(metric[key])
    result["intervals"] = {}
    for key, scores in values.items():
        scores.sort()
        result["intervals"][key] = (
            {"low": scores[int(0.025 * (len(scores) - 1))],
             "high": scores[int(0.975 * (len(scores) - 1))], "valid_draws": len(scores)}
            if scores else None
        )
    result["base_dialogues"] = len(groups)
    return result
